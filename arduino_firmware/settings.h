// =============================================================================
//  settings.h  -  Ajustes del hardware (PCA9685 + 6 servos MG996R)
// -----------------------------------------------------------------------------
//  Antes config.h (firmware probado en banco el 2026-12-02). Solo cambian los
//  nombres SERIAL_BAUD -> BAUD_RATE y WATCHDOG_MS -> WATCHDOG_TIMEOUT_MS para
//  coincidir con docs/SPEC.md. Los valores son los mismos.
// =============================================================================
#ifndef SETTINGS_H
#define SETTINGS_H

#include <Arduino.h>

#define BAUD_RATE       115200

// ---- Modulo PCA9685 ---------------------------------------------------------
#define PCA9685_ADDR    0x40        // direccion I2C por defecto
#define PCA9685_OSC_HZ  27000000UL  // oscilador interno (valor tipico)
#define SERVO_FREQ_HZ   50          // servos analogicos: 50 Hz

// Canal del PCA9685 de cada servo (Servo1 ... Servo6).
// El modulo numera los canales desde 0: si el servo 1 esta en el pin "0",
// cambia esto a {0, 1, 2, 3, 4, 5}.
const uint8_t SERVO_CH[6] = {1, 2, 3, 4, 5, 6};

// ---- Conversion angulo -> pulso ---------------------------------------------
// write(angulo) igual que la libreria Servo: 0..180 grados.
#define SERVO_MIN_US    500         // pulso a 0 grados
#define SERVO_MAX_US    2500        // pulso a 180 grados

// Correccion fina de cada servo (microsegundos), por si algun brazo no queda
// exactamente horizontal a 90 grados. ~11 us = 1 grado.
const int SERVO_OFFSET_US[6] = {0, 0, 0, 0, 0, 0};

// ---- Parametros del stewart.cpp original ------------------------------------
// Giro maximo de cada servo respecto a 90 en moveSmooth/tiltSmooth.
// El codigo original de MDN no satura: todas sus poses son 90 +- 45
// (TiltForward, MoveFront, Quadrant...). Con 45, tiltSmooth(+-90) llega
// justo a esas mismas poses. Bajalo si alguna varilla choca.
#define MAX_TILT        45
#define DELAY_2         500         // pausa de StartupMoves (ms)
#define SEQ_DELAY       200         // pausa entre pasos de las secuencias (ms)

// ---- Watchdog ---------------------------------------------------------------
// Solo actua mientras llegan tramas <pitch,roll> (control desde el PC): si dejan
// de llegar durante WATCHDOG_TIMEOUT_MS, la plataforma vuelve suave a plano.
// Cualquier otra orden (H, f, J...) lo desactiva. 0 = sin watchdog.
#define WATCHDOG_TIMEOUT_MS 250
#define WATCHDOG_RAMP_STEPS 10      // pasos de la vuelta suave a plano
#define WATCHDOG_RAMP_MS    20      // ms entre pasos (10 x 20 = 0.2 s)

#endif
