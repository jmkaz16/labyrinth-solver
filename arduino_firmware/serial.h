// =============================================================================
//  serial.h  -  Non-blocking serial line reader and replies
// -----------------------------------------------------------------------------
//  Taken as-is from the 2026-12-02 arduino_firmware.ino: 48-character buffer,
//  lines ending in '\n' or '\r', lines that are too long are dropped.
//  What to do with each line (<p,r>, letters, I/M/P/J) is decided in
//  arduino_firmware.ino.
// =============================================================================
#ifndef SERIAL_H
#define SERIAL_H

#include <Arduino.h>

void serialInit(long baudRate);

// Returns true when a full line is ready; 'line' points to it (without the
// line ending) until the next call. Never blocks.
bool serialReadLine(char *&line);

// Reads up to 'maxN' comma-separated numbers (decimals accepted, rounded).
// Returns how many were read, or 0 if something is not a number.
uint8_t serialParseNumbers(const char *s, int *out, uint8_t maxN);

void serialSendAck();                                   // "K\n"
void serialSendError(const __FlashStringHelper *msg);   // "E,<msg>\n"

#endif
