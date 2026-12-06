// =============================================================================
//  Labyrinth Solver - Stewart platform (Arduino UNO + PCA9685)
// -----------------------------------------------------------------------------
//  Bench-tested firmware (2026-12-02), split into the files of
//  docs/ARCHITECTURE.md:
//    settings.h            settings (formerly config.h)
//    serial.h/cpp          line reader and K / E replies
//    stewart.h/cpp         moves + PcaServo (formerly stewart.* and pca_servo.*)
//    arduino_firmware.ino  command handling and watchdog (this file)
//
//  Based on "6 DOF Stewart Platform" by Jorge Medina and on the team's
//  stewart.cpp. The moves are the original ones; what is new is that the
//  servos are driven through the PCA9685 module (I2C) and that everything can
//  be requested over the serial port.
//
//  Wiring:   PCA9685 VCC -> 5V    SDA -> A4    V+ -> servo power supply
//            PCA9685 GND -> GND   SCL -> A5    (5-6 V, NEVER from the Arduino)
//  Library:  "Adafruit PWM Servo Driver Library"
//
//  COMMANDS (115200 baud, one per line). The letters are the ones of the
//  original Processing sketch:
//
//    H  HomePosition     U  UpPosition       D  DownPosition
//    F  MoveFront        B  MoveBack         L  TurnLeft      R  TurnRight
//    f  TiltForward      b  TiltBack         l  TiltLeft      r  TiltRight
//    a  RotateLeft       d  RotateRight      s  L_R_Rotate
//    1  Quadrant1        2  Quadrant2        3  Quadrant3     4  Quadrant4
//    S  Square           T  Cross            o  Circle        O  TiltRotation
//    m  StartupMoves     z  RandomMoves
//
//    <pitch,roll>        tiltSmooth: TILTS          (-90..90)  <- control (with watchdog)
//    I<pitch>,<roll>     same tiltSmooth, but WITHOUT watchdog (manual / GUI)
//    M<pitch>,<roll>     moveSmooth: DISPLACES x/y  (-90..90)
//                        (90 = MAX_TILT degrees on the servo, 45 by default)
//    P<x>,<y>            movePlatform(x, y)         (0..180)
//    J<n>,<angle>        move only servo n (1-6) to an angle (0..180)
//    X                   release all servos (no signal)
//    ?                   show current angles and this help
//
//  Replies: "K" = done, "E,<reason>" = error, "# ..." = information.
//
//  WATCHDOG: while <pitch,roll> frames are arriving, if WATCHDOG_TIMEOUT_MS
//  (250 ms) go by without one, the platform smoothly returns to flat. Any
//  other command disables it, so the Serial Monitor and the GUI work as usual.
//  To tilt by hand use I<p>,<r> (with <p,r> it goes back to flat after 250 ms).
// =============================================================================
#include <Wire.h>
#include "settings.h"
#include "serial.h"
#include "stewart.h"

Stewart platform;

// Frame-mode watchdog
bool streaming = false;          // <pitch,roll> frames are arriving from the PC
unsigned long lastFrameMs = 0;
int lastPitch = 0, lastRoll = 0;

void checkWatchdog() {
#if WATCHDOG_TIMEOUT_MS > 0
  if (!streaming || millis() - lastFrameMs < WATCHDOG_TIMEOUT_MS) return;
  streaming = false;
  for (int i = WATCHDOG_RAMP_STEPS - 1; i >= 0; i--) {   // smooth return to flat
    platform.tiltSmooth(lastPitch * i / WATCHDOG_RAMP_STEPS, lastRoll * i / WATCHDOG_RAMP_STEPS);
    delay(WATCHDOG_RAMP_MS);
  }
  lastPitch = lastRoll = 0;
  Serial.println(F("# watchdog: no frames, platform back to flat"));
#endif
}

void printHelp() {
  Serial.println(F("# H home  U up  D down  F/B/L/R move  f/b/l/r tilt"));
  Serial.println(F("# a/d rotate  s rotate L-R  1-4 quadrants  S square  T cross"));
  Serial.println(F("# o circle  O tilt-rotation  m startup  z random  X release"));
  Serial.println(F("# <p,r> control with watchdog  I<p>,<r> tilt  M<p>,<r> displace (moveSmooth)  P<x>,<y> movePlatform"));
  Serial.println(F("# J<n>,<ang> single servo"));
}

void printStatus() {
  Serial.print(F("# servos="));
  for (int n = 1; n <= 6; n++) {
    Serial.print(platform.readServo(n));
    if (n < 6) Serial.print('/');
  }
  Serial.println();
}

// Single-letter commands (from the original sketch).
bool runLetter(char c) {
  switch (c) {
    case 'H': platform.HomePosition(); break;
    case 'U': platform.UpPosition();   break;
    case 'D': platform.DownPosition(); break;
    case 'F': platform.MoveFront();    break;
    case 'B': platform.MoveBack();     break;
    case 'L': platform.TurnLeft();     break;
    case 'R': platform.TurnRight();    break;
    case 'f': platform.TiltForward();  break;
    case 'b': platform.TiltBack();     break;
    case 'l': platform.TiltLeft();     break;
    case 'r': platform.TiltRight();    break;
    case 'a': platform.RotateLeft();   break;
    case 'd': platform.RotateRight();  break;
    case 's': platform.L_R_Rotate();   break;
    case '1': platform.Quadrant1();    break;
    case '2': platform.Quadrant2();    break;
    case '3': platform.Quadrant3();    break;
    case '4': platform.Quadrant4();    break;
    case 'S': platform.Square();       break;
    case 'T': platform.Cross();        break;
    case 'o': platform.Circle();       break;
    case 'O': platform.TiltRotation(); break;
    case 'm': platform.StartupMoves(); break;
    case 'z': platform.RandomMoves();  break;
    case 'X': platform.off();          break;
    default:  return false;
  }
  return true;
}

void handleLine(char *line) {
  int v[2];

  // <pitch,roll> -> tiltSmooth (frame sent by the vision loop)
  if (line[0] == '<') {
    char *close = strchr(line, '>');
    if (!close || close[1] != '\0') { serialSendError(F("format <pitch,roll>")); return; }
    *close = '\0';
    if (serialParseNumbers(line + 1, v, 2) != 2) { serialSendError(F("format <pitch,roll>")); return; }
    platform.tiltSmooth(v[0], v[1]);
    lastPitch = constrain(v[0], -90, 90);
    lastRoll  = constrain(v[1], -90, 90);
    streaming = true;
    lastFrameMs = millis();
    serialSendAck();
    return;
  }

  // Any other command (except '?') leaves frame mode: no watchdog
  if (!(line[0] == '?' && line[1] == '\0')) streaming = false;

  // Single-letter commands
  if (line[1] == '\0') {
    if (line[0] == '?') { printStatus(); printHelp(); serialSendAck(); return; }
    if (runLetter(line[0])) { serialSendAck(); return; }
    serialSendError(F("unknown command (send ? for help)"));
    return;
  }

  // Commands with numbers
  switch (line[0]) {
    case 'I':
      if (serialParseNumbers(line + 1, v, 2) != 2) { serialSendError(F("usage: I<pitch>,<roll>")); return; }
      platform.tiltSmooth(v[0], v[1]);
      break;
    case 'M':
      if (serialParseNumbers(line + 1, v, 2) != 2) { serialSendError(F("usage: M<pitch>,<roll>")); return; }
      platform.moveSmooth(v[0], v[1]);
      break;
    case 'P':
      if (serialParseNumbers(line + 1, v, 2) != 2) { serialSendError(F("usage: P<x>,<y>")); return; }
      platform.movePlatform(v[0], v[1]);
      break;
    case 'J':
      if (serialParseNumbers(line + 1, v, 2) != 2 || v[0] < 1 || v[0] > 6) {
        serialSendError(F("usage: J<n>,<angle> (n = 1-6)")); return;
      }
      platform.writeServo(v[0], v[1]);
      break;
    default:
      serialSendError(F("unknown command (send ? for help)"));
      return;
  }
  serialSendAck();
}

void setup() {
  serialInit(BAUD_RATE);
  Wire.begin();
  platform.init();
  Serial.println(F("# Stewart ready (PCA9685). Servos limp until the first command."));
  Serial.println(F("# Send H to go home, ? for help."));
}

void loop() {
  char *line;
  while (serialReadLine(line)) handleLine(line);
  checkWatchdog();
}
