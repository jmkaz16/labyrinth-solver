// =============================================================================
//  settings.h  -  Hardware settings (PCA9685 + 6 MG996R servos)
// -----------------------------------------------------------------------------
//  Formerly config.h (bench-tested firmware, 2026-12-02). Only SERIAL_BAUD ->
//  BAUD_RATE and WATCHDOG_MS -> WATCHDOG_TIMEOUT_MS were renamed to match
//  docs/SPEC.md. The values are unchanged.
// =============================================================================
#ifndef SETTINGS_H
#define SETTINGS_H

#include <Arduino.h>

#define BAUD_RATE 115200

// ---- I2C pins ---------------------------------------------------------------
// Arduino UNO configuration
// #define SDA_PIN A4
// #define SCL_PIN A5
// ESP32 configuration
#if defined(ESP32)
#define SDA_PIN 21
#define SCL_PIN 22
#endif

// ---- PCA9685 module ---------------------------------------------------------
#define PCA9685_ADDR 0x40          // default I2C address
#define PCA9685_OSC_HZ 27000000UL  // internal oscillator (typical value)
#define SERVO_FREQ_HZ 50           // analog servos: 50 Hz

// PCA9685 channel of each servo (Servo1 ... Servo6).
// The module numbers its channels from 0: if servo 1 is on pin "0",
// change this to {0, 1, 2, 3, 4, 5}.
const uint8_t SERVO_CH[6] = {1, 2, 3, 4, 5, 6};

// ---- Angle -> pulse conversion ----------------------------------------------
// write(angle) works like the Servo library: 0..180 degrees.
#define SERVO_MIN_US 500   // pulse at 0 degrees
#define SERVO_MAX_US 2500  // pulse at 180 degrees

// Fine correction for each servo (microseconds), in case an arm is not
// exactly horizontal at 90 degrees. ~11 us = 1 degree.
const int SERVO_OFFSET_US[6] = {88, 88, -88, 88, -88, -88};

// ---- Parameters of the original stewart.cpp --------------------------------
// Maximum rotation of each servo around 90 in moveSmooth/tiltSmooth.
// The original MDN code never saturates: all its poses are 90 +- 45
// (TiltForward, MoveFront, Quadrant...). With 45, tiltSmooth(+-90) reaches
// exactly those same poses. Lower it if a rod hits something.
#define MAX_TILT 40
#define DELAY_2 500    // StartupMoves pause (ms)
#define SEQ_DELAY 200  // pause between sequence steps (ms)

// ---- Watchdog ---------------------------------------------------------------
// Only active while <pitch,roll> frames are arriving (control from the PC): if
// they stop for WATCHDOG_TIMEOUT_MS, the platform smoothly returns to flat.
// Any other command (H, f, J...) disables it. 0 = no watchdog.
#define WATCHDOG_TIMEOUT_MS 250
#define WATCHDOG_RAMP_STEPS 10  // steps of the smooth return to flat
#define WATCHDOG_RAMP_MS 20     // ms between steps (10 x 20 = 0.2 s)

#endif
