// =============================================================================
//  Labyrinth Solver - Plataforma Stewart (Arduino UNO + PCA9685)
// -----------------------------------------------------------------------------
//  Firmware probado en banco el 2026-12-02,
//  repartido en los archivos de docs/ARCHITECTURE.md:
//    settings.h   ajustes (antes config.h)
//    serial.h/cpp lectura de lineas y respuestas K / E
//    stewart.h/cpp movimientos + PcaServo (antes stewart.* y pca_servo.*)
//    arduino_firmware.ino  interpretacion de ordenes y watchdog (este archivo)
//
//  Basado en "6 DOF Stewart Platform" de Jorge Medina y en el stewart.cpp del
//  equipo. Los movimientos son los originales; lo nuevo es que los servos van
//  por el modulo PCA9685 (I2C) y que todo se puede pedir por el puerto serie.
//
//  Conexiones:  PCA9685 VCC -> 5V    SDA -> A4    V+ -> fuente de los servos
//               PCA9685 GND -> GND   SCL -> A5    (5-6 V, NUNCA del Arduino)
//  Libreria:    "Adafruit PWM Servo Driver Library"
//
//  ORDENES (115200 baudios, una por linea). Las letras son las del sketch
//  original de Processing:
//
//    H  HomePosition     U  UpPosition       D  DownPosition
//    F  MoveFront        B  MoveBack         L  TurnLeft      R  TurnRight
//    f  TiltForward      b  TiltBack         l  TiltLeft      r  TiltRight
//    a  RotateLeft       d  RotateRight      s  L_R_Rotate
//    1  Quadrant1        2  Quadrant2        3  Quadrant3     4  Quadrant4
//    S  Square           T  Cross            o  Circle        O  TiltRotation
//    m  StartupMoves     z  RandomMoves
//
//    <pitch,roll>        tiltSmooth: INCLINA        (-90..90)  <- control (con watchdog)
//    I<pitch>,<roll>     tiltSmooth igual, pero SIN watchdog (manual / GUI)
//    M<pitch>,<roll>     moveSmooth: DESPLAZA x/y   (-90..90)
//                        (90 = MAX_TILT grados en el servo, 45 por defecto)
//    P<x>,<y>            movePlatform(x, y)         (0..180)
//    J<n>,<angulo>       mover solo el servo n (1-6) a un angulo (0..180)
//    X                   soltar todos los servos (sin senal)
//    ?                   ver angulos actuales y esta ayuda
//
//  Respuestas: "K" = hecho, "E,<motivo>" = error, "# ..." = informacion.
//
//  WATCHDOG: mientras llegan tramas <pitch,roll>, si pasan WATCHDOG_TIMEOUT_MS
//  (250 ms) sin ninguna, la plataforma vuelve suave a plano. Cualquier otra
//  orden lo desactiva, asi que el Monitor serie y la GUI funcionan igual.
//  Para inclinar a mano usa I<p>,<r> (con <p,r> vuelve a plano a los 250 ms).
// =============================================================================
#include <Wire.h>
#include "settings.h"
#include "serial.h"
#include "stewart.h"

Stewart platform;

// Watchdog del modo trama
bool streaming = false;          // llegan tramas <pitch,roll> desde el PC
unsigned long lastFrameMs = 0;
int lastPitch = 0, lastRoll = 0;

void checkWatchdog() {
#if WATCHDOG_TIMEOUT_MS > 0
  if (!streaming || millis() - lastFrameMs < WATCHDOG_TIMEOUT_MS) return;
  streaming = false;
  for (int i = WATCHDOG_RAMP_STEPS - 1; i >= 0; i--) {   // vuelta suave a plano
    platform.tiltSmooth(lastPitch * i / WATCHDOG_RAMP_STEPS, lastRoll * i / WATCHDOG_RAMP_STEPS);
    delay(WATCHDOG_RAMP_MS);
  }
  lastPitch = lastRoll = 0;
  Serial.println(F("# watchdog: sin tramas, plataforma a plano"));
#endif
}

void printHelp() {
  Serial.println(F("# H home  U up  D down  F/B/L/R mover  f/b/l/r inclinar"));
  Serial.println(F("# a/d rotar  s rotar L-R  1-4 cuadrantes  S cuadrado  T cruz"));
  Serial.println(F("# o circulo  O tilt-rotation  m startup  z random  X soltar"));
  Serial.println(F("# <p,r> control con watchdog  I<p>,<r> inclinar  M<p>,<r> desplazar (moveSmooth)  P<x>,<y> movePlatform"));
  Serial.println(F("# J<n>,<ang> un servo"));
}

void printStatus() {
  Serial.print(F("# servos="));
  for (int n = 1; n <= 6; n++) {
    Serial.print(platform.readServo(n));
    if (n < 6) Serial.print('/');
  }
  Serial.println();
}

// Ordenes de una sola letra (las del sketch original).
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

  // <pitch,roll> -> tiltSmooth (trama que usara la vision)
  if (line[0] == '<') {
    char *close = strchr(line, '>');
    if (!close || close[1] != '\0') { serialSendError(F("formato <pitch,roll>")); return; }
    *close = '\0';
    if (serialParseNumbers(line + 1, v, 2) != 2) { serialSendError(F("formato <pitch,roll>")); return; }
    platform.tiltSmooth(v[0], v[1]);
    lastPitch = constrain(v[0], -90, 90);
    lastRoll  = constrain(v[1], -90, 90);
    streaming = true;
    lastFrameMs = millis();
    serialSendAck();
    return;
  }

  // Cualquier otra orden (menos '?') saca del modo trama: sin watchdog
  if (!(line[0] == '?' && line[1] == '\0')) streaming = false;

  // Ordenes de una letra
  if (line[1] == '\0') {
    if (line[0] == '?') { printStatus(); printHelp(); serialSendAck(); return; }
    if (runLetter(line[0])) { serialSendAck(); return; }
    serialSendError(F("orden desconocida (envia ? para ver la ayuda)"));
    return;
  }

  // Ordenes con numeros
  switch (line[0]) {
    case 'I':
      if (serialParseNumbers(line + 1, v, 2) != 2) { serialSendError(F("uso: I<pitch>,<roll>")); return; }
      platform.tiltSmooth(v[0], v[1]);
      break;
    case 'M':
      if (serialParseNumbers(line + 1, v, 2) != 2) { serialSendError(F("uso: M<pitch>,<roll>")); return; }
      platform.moveSmooth(v[0], v[1]);
      break;
    case 'P':
      if (serialParseNumbers(line + 1, v, 2) != 2) { serialSendError(F("uso: P<x>,<y>")); return; }
      platform.movePlatform(v[0], v[1]);
      break;
    case 'J':
      if (serialParseNumbers(line + 1, v, 2) != 2 || v[0] < 1 || v[0] > 6) {
        serialSendError(F("uso: J<n>,<angulo> (n = 1-6)")); return;
      }
      platform.writeServo(v[0], v[1]);
      break;
    default:
      serialSendError(F("orden desconocida (envia ? para ver la ayuda)"));
      return;
  }
  serialSendAck();
}

void setup() {
  serialInit(BAUD_RATE);
  Wire.begin();
  platform.init();
  Serial.println(F("# Stewart lista (PCA9685). Servos sueltos hasta la primera orden."));
  Serial.println(F("# Envia H para ir a reposo, ? para ver la ayuda."));
}

void loop() {
  char *line;
  while (serialReadLine(line)) handleLine(line);
  checkWatchdog();
}
