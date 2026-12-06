//Functions for moving a 6 DOF Stewart Platform
//Fuente: *6 DOF Stewart Platform by Jorge Medina.
//Adaptado al modulo PCA9685: los servos se manejan con PcaServo en vez de Servo.
//Firmware probado en banco el 2026-12-02 (antes stewart.h + pca_servo.h).

#ifndef STEWART_H
#define STEWART_H

#include <Arduino.h>
#include <Adafruit_PWMServoDriver.h>
#include "settings.h"

// -----------------------------------------------------------------------------
//  PcaServo - sustituto de la clase Servo para servos en un PCA9685
//  Tiene los mismos metodos que se usaban de <Servo.h> (attach / write / read /
//  detach), asi el codigo de stewart.cpp sigue escrito igual que el original.
// -----------------------------------------------------------------------------
class PcaServo {
  public:
    // Asocia el servo a un canal del modulo. offsetUs corrige el centrado.
    void attach(Adafruit_PWMServoDriver *driver, uint8_t channel, int offsetUs = 0);

    // Igual que Servo::write: angulo de 0 a 180 grados.
    void write(int angle);

    // Igual, pero en decimas de grado (0..1800) para movimientos finos.
    void writeTenths(int angle10);

    // Ultimo angulo escrito.
    int read() const { return lastAngle; }

    // Quita la senal: el servo queda suelto (sin fuerza).
    void detach();

  private:
    Adafruit_PWMServoDriver *pwm = nullptr;
    uint8_t ch = 0;
    int offset = 0;
    int lastAngle = 90;
};

class Stewart {
  private:
    Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver(PCA9685_ADDR);

    PcaServo Servo1;
    PcaServo Servo2;
    PcaServo Servo3;
    PcaServo Servo4;
    PcaServo Servo5;
    PcaServo Servo6;

    int maxTilt = MAX_TILT;

    int  scale10(int v);
    void writeAround90(int d1, int d2, int d3, int d4, int d5, int d6);

  public:

    // Arranca el PCA9685 y asocia cada servo a su canal (settings.h).
    // Los servos NO reciben senal hasta la primera orden de movimiento.
    void init(int maxTilt = MAX_TILT);

    void moveSmooth(int pitch, int roll);   // desplaza x/y (reparto MoveFront/TurnRight)
    void tiltSmooth(int pitch, int roll);   // inclina (patrones Tilt*)
    void movePlatform(int x, int y);

    // Utilidades anadidas
    void writeServo(int n, int angle);      // mover un solo servo (1-6)
    void off();                             // todos sin senal (sueltos)
    int  readServo(int n);                  // ultimo angulo enviado al servo n

    // Posiciones basicas
    void HomePosition();
    void DownPosition();
    void UpPosition();

    // Movimientos direccionales y giros
    void TurnLeft();
    void TurnRight();
    void MoveBack();
    void MoveFront();
    void TiltBack();
    void TiltForward();
    void TiltLeft();
    void TiltRight();
    void RotateRight();
    void RotateLeft();
    void L_R_Rotate();

    // Cuadrantes diagonales
    void Quadrant1();
    void Quadrant2();
    void Quadrant3();
    void Quadrant4();

    // Secuencias definidas
    void Square();
    void Cross();
    void Circle();
    void TiltRotation();
    void RandomMoves();
    void StartupMoves();
};

#endif
