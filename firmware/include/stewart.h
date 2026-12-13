// Functions for moving a 6 DOF Stewart Platform
// Source: *6 DOF Stewart Platform by Jorge Medina.
// Adapted to the PCA9685 module: servos are driven with PcaServo instead of Servo.
// Bench-tested firmware, 2026-12-02 (formerly stewart.h + pca_servo.h).

#ifndef STEWART_H
#define STEWART_H

#include <Adafruit_PWMServoDriver.h>
#include <Arduino.h>

#include "config.h"

// -----------------------------------------------------------------------------
//  PcaServo - replacement for the Servo class for servos on a PCA9685
//  It has the same methods that were used from <Servo.h> (attach / write / read /
//  detach), so stewart.cpp is still written like the original.
// -----------------------------------------------------------------------------
class PcaServo {
    public:
        // Binds the servo to a module channel. offsetUs corrects the centring.
        void attach(Adafruit_PWMServoDriver* driver, uint8_t channel, int offsetUs = 0);

        // Same as Servo::write: angle from 0 to 180 degrees.
        void write(int angle);

        // Same, but in tenths of a degree (0..1800) for fine moves.
        void writeTenths(int angle10);

        // Last angle written.
        int read() const { return lastAngle; }

        // Removes the signal: the servo goes limp (no torque).
        void detach();

    private:
        Adafruit_PWMServoDriver* pwm = nullptr;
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

        int scale10(int v);
        void writeAround90(int d1, int d2, int d3, int d4, int d5, int d6);

    public:
        // Starts the PCA9685 and binds each servo to its channel (settings.h).
        // The servos get NO signal until the first motion command.
        void init(int maxTilt = MAX_TILT);

        void moveSmooth(int pitch, int roll);  // displaces x/y (MoveFront/TurnRight mixing)
        void tiltSmooth(int pitch, int roll);  // tilts (Tilt* patterns)
        void movePlatform(int x, int y);

        // Everything at once (gamepad), each value in -90..90: tilt, shift, turn (+ = right) and
        // height (+ = up). If a servo would pass MAX_TILT, the whole pose is scaled down.
        void poseSmooth(int tiltPitch, int tiltRoll, int movePitch, int moveRoll, int turn, int height);

        // Added utilities
        void writeServo(int n, int angle);  // move a single servo (1-6)
        void off();                         // all servos without signal (limp)
        int readServo(int n);               // last angle sent to servo n

        // Basic positions
        void HomePosition();
        void DownPosition();
        void UpPosition();

        // Directional moves and rotations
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

        // Diagonal quadrants
        void Quadrant1();
        void Quadrant2();
        void Quadrant3();
        void Quadrant4();

        // Predefined sequences
        void Square();
        void Cross();
        void Circle();
        void TiltRotation();
        void RandomMoves();
        void StartupMoves();
};

#endif
