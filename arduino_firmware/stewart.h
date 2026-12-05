//Functions for moving a 6 DOF Stewart Platform
//Fuente: *6 DOF Stewart Platform by Jorge Medina.

#ifndef STEWART_H
#define STEWART_H

#include <Arduino.h>
#include <Servo.h>

class Stewart {
  private:
    Servo Servo1;
    Servo Servo2;
    Servo Servo3;
    Servo Servo4;
    Servo Servo5;
    Servo Servo6;

    int DELAY_2 = 500;
    int maxTilt = 20;

  public:

    void init(int pin1 = 3, int pin2 = 5, int pin3 = 6, int pin4 = 9, int pin5 = 10, int pin6 = 11, int maxTilt = 20);

    void moveSmooth(int pitch, int roll);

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