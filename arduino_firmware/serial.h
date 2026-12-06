// =============================================================================
//  serial.h  -  Lectura no bloqueante de lineas por el puerto serie y respuestas
// -----------------------------------------------------------------------------
//  Extraido tal cual del arduino_firmware.ino del 2026-12-02: buffer de 48
//  caracteres, lineas terminadas en '\n' o '\r', las demasiado largas se tiran.
//  Que hacer con cada linea (<p,r>, letras, I/M/P/J) lo decide main.ino.
// =============================================================================
#ifndef SERIAL_H
#define SERIAL_H

#include <Arduino.h>

void serialInit(long baudRate);

// Devuelve true cuando hay una linea completa; 'line' apunta a ella (sin el
// fin de linea) hasta la siguiente llamada. No bloquea.
bool serialReadLine(char *&line);

// Lee hasta 'maxN' numeros separados por comas (admite decimales, se redondean).
// Devuelve cuantos ha leido, o 0 si hay algo que no es un numero.
uint8_t serialParseNumbers(const char *s, int *out, uint8_t maxN);

void serialSendAck();                                   // "K\n"
void serialSendError(const __FlashStringHelper *msg);   // "E,<msg>\n"

#endif
