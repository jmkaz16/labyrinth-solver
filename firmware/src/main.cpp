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
//    G1 / G0             PS3 gamepad on / off (only ESP32, see gamepad.h)
//    G2                  the gamepad only reports, it does not move anything (until G0)
//    ?                   show state, current angles and this help
//
//  Replies: "K" = done, "E,<reason>" = error, "# ..." = information.
//
//  STATE MACHINE (docs/SPEC.md, section 4). The PC is the master: the Arduino
//  does not need to know the game state, it only tracks how it is being driven.
//
//    IDLE       after boot or X: servos limp (no signal) until a command.
//    MANUAL     letter / I / M / P / J commands (Serial Monitor, GUI). No watchdog.
//    GAMEPAD    G1: the PS3 gamepad moves the platform, until G0 or any other command.
//    STREAMING  <pitch,roll> frames from the PC: tiltSmooth + "K". Watchdog on.
//    LEVELING   a <0,0> frame arrived while the board was tilted (END_GAME):
//               smooth, non-blocking ramp to flat. Any other frame cancels it.
//    FAILSAFE   no frame for WATCHDOG_TIMEOUT_MS (250 ms) while STREAMING or
//               LEVELING: smooth ramp to flat, then "# watchdog ..." and wait.
//               The next frame goes back to STREAMING.
//
//    IDLE/MANUAL/FAILSAFE --<p,r>--> STREAMING --<0,0> (tilted)--> LEVELING
//    LEVELING --ramp done--> STREAMING      STREAMING/LEVELING --250 ms--> FAILSAFE
//    any --letter/I/M/P/J--> MANUAL         any --X--> IDLE
//
//  The ramp takes WATCHDOG_RAMP_STEPS x WATCHDOG_RAMP_MS (10 x 20 ms = 0.2 s)
//  and never blocks: "K" replies keep flowing while it runs.
//  "?" prints the state and the servo angles without changing the state.
// =============================================================================
#include <Wire.h>

#include "config.h"
#ifdef ESP32
#include "gamepad.h"
#endif
#include "serial.h"
#include "stewart.h"

Stewart platform;

enum State : uint8_t { STATE_IDLE, STATE_MANUAL, STATE_STREAMING, STATE_LEVELING, STATE_FAILSAFE, STATE_GAMEPAD };
State state = STATE_IDLE;
#ifdef ESP32
bool listening = false;  // G2: the gamepad only reports, in any state
#endif

int curPitch = 0, curRoll = 0;  // last tilt applied in frame mode (units)
unsigned long lastFrameMs = 0;

// Smooth ramp to flat (used by LEVELING and FAILSAFE)
int rampFromPitch = 0, rampFromRoll = 0;
uint8_t rampStep = 0;
unsigned long rampLastMs = 0;

const __FlashStringHelper* stateName(State s) {
    switch (s) {
        case STATE_IDLE:
            return F("IDLE");
        case STATE_MANUAL:
            return F("MANUAL");
        case STATE_STREAMING:
            return F("STREAMING");
        case STATE_LEVELING:
            return F("LEVELING");
        case STATE_FAILSAFE:
            return F("FAILSAFE");
        case STATE_GAMEPAD:
            return F("GAMEPAD");
    }
    return F("?");
}

void applyTilt(int pitch, int roll) {
    curPitch = pitch;
    curRoll = roll;
    platform.tiltSmooth(pitch, roll);
}

// Applies one ramp step: from rampFrom (step 0) to flat (step WATCHDOG_RAMP_STEPS).
void rampApplyStep() {
    const int left = WATCHDOG_RAMP_STEPS - rampStep;
    applyTilt((long)rampFromPitch * left / WATCHDOG_RAMP_STEPS, (long)rampFromRoll * left / WATCHDOG_RAMP_STEPS);
}

void startRamp(State target) {
    state = target;
    rampFromPitch = curPitch;
    rampFromRoll = curRoll;
    rampStep = 1;
    rampLastMs = millis();
    rampApplyStep();
}

void updateRamp() {
    if (state != STATE_LEVELING && state != STATE_FAILSAFE) return;
    if (rampStep > WATCHDOG_RAMP_STEPS) return;  // already flat
    if (millis() - rampLastMs < WATCHDOG_RAMP_MS) return;
    rampLastMs = millis();
    rampStep++;
    if (rampStep <= WATCHDOG_RAMP_STEPS) rampApplyStep();
    if (rampStep < WATCHDOG_RAMP_STEPS) return;
    rampStep = WATCHDOG_RAMP_STEPS + 1;  // ramp finished
    if (state == STATE_LEVELING) {
        state = STATE_STREAMING;  // flat, still under watchdog
    } else {
        Serial.println(F("# watchdog: no frames, platform back to flat"));
    }
}

void checkWatchdog() {
#if WATCHDOG_TIMEOUT_MS > 0
    if (state != STATE_STREAMING && state != STATE_LEVELING) return;
    if (millis() - lastFrameMs < WATCHDOG_TIMEOUT_MS) return;
    startRamp(STATE_FAILSAFE);
#endif
}

void handleFrame(int pitch, int roll) {
    pitch = constrain(pitch, -90, 90);
    roll = constrain(roll, -90, 90);
    lastFrameMs = millis();
    const bool tilted = (curPitch != 0 || curRoll != 0);
    if (pitch == 0 && roll == 0 && tilted) {
        if (state != STATE_LEVELING) startRamp(STATE_LEVELING);  // keep a ramp already running
    } else {
        applyTilt(pitch, roll);
        state = STATE_STREAMING;
    }
    serialSendAck();
}

void enterManual() {
    state = STATE_MANUAL;
    curPitch = curRoll = 0;  // frame mode starts again from a known value
}

void printHelp() {
    Serial.println(F("# H home  U up  D down  F/B/L/R move  f/b/l/r tilt"));
    Serial.println(F("# a/d rotate  s rotate L-R  1-4 quadrants  S square  T cross"));
    Serial.println(F("# o circle  O tilt-rotation  m startup  z random  X release"));
    Serial.println(
        F("# <p,r> control with watchdog  I<p>,<r> tilt  M<p>,<r> displace (moveSmooth)  P<x>,<y> movePlatform"));
    Serial.println(F("# J<n>,<ang> single servo  G1/G0 PS3 gamepad on/off, G2 only report (ESP32)"));
}

void printStatus() {
    Serial.print(F("# state="));
    Serial.println(stateName(state));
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
        case 'H':
            platform.HomePosition();
            break;
        case 'U':
            platform.UpPosition();
            break;
        case 'D':
            platform.DownPosition();
            break;
        case 'F':
            platform.MoveFront();
            break;
        case 'B':
            platform.MoveBack();
            break;
        case 'L':
            platform.TurnLeft();
            break;
        case 'R':
            platform.TurnRight();
            break;
        case 'f':
            platform.TiltForward();
            break;
        case 'b':
            platform.TiltBack();
            break;
        case 'l':
            platform.TiltLeft();
            break;
        case 'r':
            platform.TiltRight();
            break;
        case 'a':
            platform.RotateLeft();
            break;
        case 'd':
            platform.RotateRight();
            break;
        case 's':
            platform.L_R_Rotate();
            break;
        case '1':
            platform.Quadrant1();
            break;
        case '2':
            platform.Quadrant2();
            break;
        case '3':
            platform.Quadrant3();
            break;
        case '4':
            platform.Quadrant4();
            break;
        case 'S':
            platform.Square();
            break;
        case 'T':
            platform.Cross();
            break;
        case 'o':
            platform.Circle();
            break;
        case 'O':
            platform.TiltRotation();
            break;
        case 'm':
            platform.StartupMoves();
            break;
        case 'z':
            platform.RandomMoves();
            break;
        case 'X':
            platform.off();
            state = STATE_IDLE;
            curPitch = curRoll = 0;
            return true;
        default:
            return false;
    }
    enterManual();
    return true;
}

void handleLine(char* line) {
    int v[2];

    // <pitch,roll> -> frame from the PC control loop
    if (line[0] == '<') {
        char* close = strchr(line, '>');
        if (!close || close[1] != '\0') {
            serialSendError(F("format <pitch,roll>"));
            return;
        }
        *close = '\0';
        if (serialParseNumbers(line + 1, v, 2) != 2) {
            serialSendError(F("format <pitch,roll>"));
            return;
        }
        handleFrame(v[0], v[1]);
        return;
    }

    // Single-letter commands
    if (line[1] == '\0') {
        if (line[0] == '?') {
            printStatus();
            printHelp();
            serialSendAck();
            return;
        }
        if (runLetter(line[0])) {
            serialSendAck();
            return;
        }
        serialSendError(F("unknown command (send ? for help)"));
        return;
    }

    // Commands with numbers
    switch (line[0]) {
        case 'I':
            if (serialParseNumbers(line + 1, v, 2) != 2) {
                serialSendError(F("usage: I<pitch>,<roll>"));
                return;
            }
            platform.tiltSmooth(v[0], v[1]);
            break;
        case 'M':
            if (serialParseNumbers(line + 1, v, 2) != 2) {
                serialSendError(F("usage: M<pitch>,<roll>"));
                return;
            }
            platform.moveSmooth(v[0], v[1]);
            break;
        case 'P':
            if (serialParseNumbers(line + 1, v, 2) != 2) {
                serialSendError(F("usage: P<x>,<y>"));
                return;
            }
            platform.movePlatform(v[0], v[1]);
            break;
        case 'J':
            if (serialParseNumbers(line + 1, v, 2) != 2 || v[0] < 1 || v[0] > 6) {
                serialSendError(F("usage: J<n>,<angle> (n = 1-6)"));
                return;
            }
            platform.writeServo(v[0], v[1]);
            break;
        case 'G':
#ifdef ESP32
            if (serialParseNumbers(line + 1, v, 1) != 1 || v[0] < 0 || v[0] > 2) {
                serialSendError(F("usage: G0, G1 or G2"));
                return;
            }
            listening = false;
            if (v[0] == 2) {
                if (state == STATE_GAMEPAD) {
                    gamepadStop(platform);
                    enterManual();
                }
                listening = gamepadListen();
                if (listening)
                    serialSendAck();
                else
                    serialSendError(F("Bluetooth did not start"));
                return;
            }
            if (v[0] == 1) {
                if (!gamepadStart(platform)) {
                    serialSendError(F("Bluetooth did not start"));
                    return;
                }
                state = STATE_GAMEPAD;
                curPitch = curRoll = 0;
                serialSendAck();
                return;
            }
            if (state != STATE_GAMEPAD) {  // nothing to stop: the platform is not touched
                serialSendAck();
                return;
            }
            gamepadStop(platform);
            break;
#else
            serialSendError(F("the gamepad needs an ESP32"));
            return;
#endif
        default:
            serialSendError(F("unknown command (send ? for help)"));
            return;
    }
    enterManual();
    serialSendAck();
}

void setup() {
    serialInit(BAUD_RATE);
#if defined(ESP32)
    Wire.setPins(SDA_PIN, SCL_PIN);
#endif
    Wire.begin();
    platform.init();
    Serial.println(F("# Stewart ready (PCA9685). Servos limp until the first command."));
    Serial.println(F("# Send H to go home, ? for help."));
}

void loop() {
    char* line;
    while (serialReadLine(line)) handleLine(line);
    checkWatchdog();
    updateRamp();
#ifdef ESP32
    if (state == STATE_GAMEPAD) gamepadUpdate(platform);
    if (listening) gamepadListenUpdate(platform);
#endif
}
