#include "stewart.h"

#include <Wire.h>

// -----------------------------------------------------------------------------
//  PcaServo (formerly pca_servo.cpp)
// -----------------------------------------------------------------------------
void PcaServo::attach(Adafruit_PWMServoDriver* driver, uint8_t channel, int offsetUs) {
    pwm = driver;
    ch = channel;
    offset = offsetUs;
}

void PcaServo::write(int angle) { writeTenths(constrain(angle, 0, 180) * 10); }

void PcaServo::writeTenths(int angle10) {
    if (!pwm) return;
    angle10 = constrain(angle10, 0, 1800);
    lastAngle = (angle10 + 5) / 10;
    // Same conversion as the Servo library: 0..180 degrees -> MIN..MAX us
    const long us = map(angle10, 0, 1800, SERVO_MIN_US, SERVO_MAX_US) + offset;
    pwm->writeMicroseconds(ch, (uint16_t)constrain(us, SERVO_MIN_US, SERVO_MAX_US));
}

void PcaServo::detach() {
    if (!pwm) return;
    pwm->setPWM(ch, 0, 4096);  // output always low: no pulses
}

// -----------------------------------------------------------------------------
//  Initialisation: the only difference from the original (PCA9685 instead of pins)
// -----------------------------------------------------------------------------
void Stewart::init(int maxTilt) {
    this->maxTilt = maxTilt;

    pwm.begin();
    Wire.setClock(400000);
    pwm.setOscillatorFrequency(PCA9685_OSC_HZ);
    pwm.setPWMFreq(SERVO_FREQ_HZ);
    delay(10);

    Servo1.attach(&pwm, SERVO_CH[0], SERVO_OFFSET_US[0]);
    Servo2.attach(&pwm, SERVO_CH[1], SERVO_OFFSET_US[1]);
    Servo3.attach(&pwm, SERVO_CH[2], SERVO_OFFSET_US[2]);
    Servo4.attach(&pwm, SERVO_CH[3], SERVO_OFFSET_US[3]);
    Servo5.attach(&pwm, SERVO_CH[4], SERVO_OFFSET_US[4]);
    Servo6.attach(&pwm, SERVO_CH[5], SERVO_OFFSET_US[5]);

    off();  // at startup the servos get no signal (same as with the Servo library)
}

// -----------------------------------------------------------------------------
//  Added utilities
// -----------------------------------------------------------------------------
void Stewart::writeServo(int n, int angle) {
    switch (n) {
        case 1:
            Servo1.write(angle);
            break;
        case 2:
            Servo2.write(angle);
            break;
        case 3:
            Servo3.write(angle);
            break;
        case 4:
            Servo4.write(angle);
            break;
        case 5:
            Servo5.write(angle);
            break;
        case 6:
            Servo6.write(angle);
            break;
    }
}

int Stewart::readServo(int n) {
    switch (n) {
        case 1:
            return Servo1.read();
        case 2:
            return Servo2.read();
        case 3:
            return Servo3.read();
        case 4:
            return Servo4.read();
        case 5:
            return Servo5.read();
        case 6:
            return Servo6.read();
    }
    return -1;
}

void Stewart::off() {
    Servo1.detach();
    Servo2.detach();
    Servo3.detach();
    Servo4.detach();
    Servo5.detach();
    Servo6.detach();
}

// -----------------------------------------------------------------------------
//  Original code (team stewart.cpp / MDN.SP by Jorge Medina)
// -----------------------------------------------------------------------------
// pitch/roll in -90..90 -> servo rotation in TENTHS of a degree (-maxTilt..maxTilt).
// Same as the original map(...), but in tenths so that steps of 1 are noticeable.
int Stewart::scale10(int v) {
    v = constrain(v, -90, 90);
    return (int)((long)v * maxTilt * 10 / 90);
}

// Writes the 6 servos around 90 (in tenths), saturating at 90 +- maxTilt.
void Stewart::writeAround90(int d1, int d2, int d3, int d4, int d5, int d6) {
    const int lo = (90 - maxTilt) * 10, hi = (90 + maxTilt) * 10;
    Servo1.writeTenths(constrain(900 + d1, lo, hi));
    Servo2.writeTenths(constrain(900 + d2, lo, hi));
    Servo3.writeTenths(constrain(900 + d3, lo, hi));
    Servo4.writeTenths(constrain(900 + d4, lo, hi));
    Servo5.writeTenths(constrain(900 + d5, lo, hi));
    Servo6.writeTenths(constrain(900 + d6, lo, hi));
}

void Stewart::moveSmooth(int pitch, int roll) {
    // DISPLACES the platform in x/y (does not tilt it). Original mixing:
    //    MoveFront:  S1(-), S2(-), S3(-), S4(+), S5(+), S6(+)
    //    TurnRight:  S1(-), S2(0), S3(+), S4(+), S5(0), S6(-)
    //  negative pitch -- forward      positive roll -- right
    int deltaPitch = -scale10(pitch);  // = map(pitch, 90, -90, -maxTilt, maxTilt)
    int deltaRoll = scale10(roll);     // = map(roll, -90, 90, -maxTilt, maxTilt)

    writeAround90(-deltaPitch - deltaRoll, -deltaPitch, -deltaPitch + deltaRoll, deltaPitch + deltaRoll, deltaPitch,
                  deltaPitch - deltaRoll);
}

void Stewart::tiltSmooth(int pitch, int roll) {
    // TILTS the platform. Same mixing as moveSmooth but with the original
    // tilt patterns:
    //    TiltBack  (pitch +):  S1(+), S2(+), S3(-), S4(+), S5(-), S6(-)
    //    TiltRight (roll  +):  S1(+), S2(-), S3(+), S4(+), S5(-), S6(+)
    //  negative pitch -- tilts forward (TiltForward)
    //  negative roll  -- tilts left (TiltLeft)
    // With maxTilt = 45, tiltSmooth(90, 0) is exactly TiltBack().
    int dP = scale10(pitch);
    int dR = scale10(roll);

    writeAround90(dP + dR, dP - dR, -dP + dR, dP + dR, -dP - dR, -dP + dR);
}

void Stewart::poseSmooth(int tiltPitch, int tiltRoll, int movePitch, int moveRoll, int turn, int height) {
    // Sum of the mixings of tiltSmooth, moveSmooth, RotateRight (all +) and UpPosition (+ - + - + -)
    const int dP = scale10(tiltPitch), dR = scale10(tiltRoll);
    const int mP = -scale10(movePitch), mR = scale10(moveRoll);
    const int t = scale10(turn), h = scale10(height);
    long d[6] = {
        (long)dP + dR - mP - mR + t + h, (long)dP - dR - mP + t - h,  (long)-dP + dR - mP + mR + t + h,
        (long)dP + dR + mP + mR + t - h, (long)-dP - dR + mP + t + h, (long)-dP + dR + mP - mR + t - h,
    };
    const long limit = maxTilt * 10L;
    long most = limit;
    for (int i = 0; i < 6; i++) most = max(most, labs(d[i]));
    for (int i = 0; i < 6; i++) d[i] = d[i] * limit / most;  // keeps the direction of the move
    writeAround90(d[0], d[1], d[2], d[3], d[4], d[5]);
}

void Stewart::movePlatform(int x, int y) {
    if ((x >= 120 && x <= 180) && (y >= 120 && y <= 180))
        Quadrant1();
    else if ((x >= 120 && x <= 180) && (y >= 0 && y <= 60))
        Quadrant2();
    else if ((x >= 0 && x <= 60) && (y >= 0 && y <= 60))
        Quadrant3();
    else if ((x >= 0 && x <= 60) && (y >= 120 && y <= 180))
        Quadrant4();
    else if (x >= 0 && x < 60)
        MoveBack();
    else if (x > 120 && x <= 180)
        MoveFront();
    else if (y >= 0 && y < 60)
        TurnLeft();
    else if (y > 120 && y <= 180)
        TurnRight();
    else
        HomePosition();
}

void Stewart::HomePosition() {
    Servo1.write(90);
    Servo2.write(90);
    Servo3.write(90);
    Servo4.write(90);
    Servo5.write(90);
    Servo6.write(90);
}

// NOTE: on our build Up and Down came out reversed compared to the original,
// so their angles have been swapped.
void Stewart::DownPosition() {
    Servo1.write(0);
    Servo2.write(180);
    Servo3.write(0);
    Servo4.write(180);
    Servo5.write(0);
    Servo6.write(180);
}

void Stewart::UpPosition() {
    Servo1.write(180);
    Servo2.write(0);
    Servo3.write(180);
    Servo4.write(0);
    Servo5.write(180);
    Servo6.write(0);
}

void Stewart::TurnLeft() {
    Servo1.write(135);
    Servo2.write(90);
    Servo3.write(45);
    Servo4.write(45);
    Servo5.write(90);
    Servo6.write(135);
}

void Stewart::TurnRight() {
    Servo1.write(45);
    Servo2.write(90);
    Servo3.write(135);
    Servo4.write(135);
    Servo5.write(90);
    Servo6.write(45);
}

void Stewart::MoveBack() {
    Servo1.write(135);
    Servo2.write(135);
    Servo3.write(135);
    Servo4.write(45);
    Servo5.write(45);
    Servo6.write(45);
}

void Stewart::MoveFront() {
    Servo1.write(45);
    Servo2.write(45);
    Servo3.write(45);
    Servo4.write(135);
    Servo5.write(135);
    Servo6.write(135);
}

void Stewart::TiltBack() {
    Servo1.write(135);
    Servo2.write(135);
    Servo3.write(45);
    Servo4.write(135);
    Servo5.write(45);
    Servo6.write(45);
}

void Stewart::RotateRight() {
    Servo1.write(135);
    Servo2.write(135);
    Servo3.write(135);
    Servo4.write(135);
    Servo5.write(135);
    Servo6.write(135);
}

void Stewart::RotateLeft() {
    Servo1.write(45);
    Servo2.write(45);
    Servo3.write(45);
    Servo4.write(45);
    Servo5.write(45);
    Servo6.write(45);
}

void Stewart::L_R_Rotate() {
    RotateLeft();
    delay(SEQ_DELAY);
    RotateRight();
}

void Stewart::TiltForward() {
    Servo1.write(45);
    Servo2.write(45);
    Servo4.write(45);
    Servo3.write(145);
    Servo5.write(135);
    Servo6.write(135);
}

void Stewart::TiltLeft() {
    Servo1.write(45);
    Servo2.write(135);
    Servo3.write(45);
    Servo4.write(45);
    Servo5.write(135);
    Servo6.write(45);
}

void Stewart::TiltRight() {
    Servo1.write(135);
    Servo2.write(45);
    Servo3.write(135);
    Servo4.write(135);
    Servo5.write(45);
    Servo6.write(135);
}

void Stewart::Quadrant1() {
    Servo1.write(45);
    Servo2.write(45);
    Servo3.write(135);
    Servo4.write(135);
    Servo5.write(135);
    Servo6.write(45);
}

void Stewart::Quadrant2() {
    Servo1.write(135);
    Servo2.write(45);
    Servo3.write(45);
    Servo4.write(45);
    Servo5.write(135);
    Servo6.write(135);
}

void Stewart::Quadrant3() {
    Servo1.write(135);
    Servo2.write(135);
    Servo3.write(45);
    Servo4.write(45);
    Servo5.write(45);
    Servo6.write(135);
}

void Stewart::Quadrant4() {
    Servo1.write(45);
    Servo2.write(135);
    Servo3.write(135);
    Servo4.write(135);
    Servo5.write(45);
    Servo6.write(45);
}

void Stewart::Square() {
    MoveFront();
    delay(SEQ_DELAY);
    TurnLeft();
    delay(SEQ_DELAY);
    MoveBack();
    delay(SEQ_DELAY);
    TurnRight();
}

void Stewart::Cross() {
    HomePosition();
    delay(SEQ_DELAY);
    MoveFront();
    delay(SEQ_DELAY);
    HomePosition();
    delay(SEQ_DELAY);
    TurnLeft();
    delay(SEQ_DELAY);
    HomePosition();
    delay(SEQ_DELAY);
    MoveBack();
    delay(SEQ_DELAY);
    HomePosition();
    delay(SEQ_DELAY);
    TurnRight();
}

void Stewart::Circle() {
    Quadrant1();
    delay(SEQ_DELAY);
    Quadrant2();
    delay(SEQ_DELAY);
    Quadrant3();
    delay(SEQ_DELAY);
    Quadrant4();
    delay(SEQ_DELAY);
    Quadrant1();
}

void Stewart::TiltRotation() {
    TiltForward();
    delay(SEQ_DELAY);
    TiltLeft();
    delay(SEQ_DELAY);
    TiltBack();
    delay(SEQ_DELAY);
    TiltRight();
    delay(SEQ_DELAY);
}

void Stewart::RandomMoves() {
    for (int pos = 0; pos < 180; pos += 10) {
        Servo1.write((int)random(0, 180));
        Servo2.write((int)random(0, 180));
        Servo3.write((int)random(0, 180));
        Servo4.write((int)random(0, 180));
        Servo5.write((int)random(0, 180));
        Servo6.write((int)random(0, 180));
        delay(100);
    }
}

void Stewart::StartupMoves() {
    for (int i = 0; i < 4; i++) {
        Servo1.write((int)random(0, 170));
        Servo2.write((int)random(0, 170));
        Servo3.write((int)random(0, 170));
        Servo4.write((int)random(0, 170));
        Servo5.write((int)random(0, 170));
        Servo6.write((int)random(0, 170));
        delay(DELAY_2);
    }
    HomePosition();
    delay(DELAY_2);
}
