#include "serial.h"

static char lineBuf[48];
static uint8_t lineLen = 0;
static bool discarding = false;   // tirando el resto de una linea demasiado larga

void serialInit(long baudRate) {
  Serial.begin(baudRate);
}

bool serialReadLine(char *&line) {
  while (Serial.available()) {
    const char c = Serial.read();
    if (c == '\n' || c == '\r') {
      const bool complete = (lineLen > 0 && !discarding);
      lineBuf[lineLen] = '\0';
      lineLen = 0;
      discarding = false;
      if (complete) {
        line = lineBuf;
        return true;
      }
    } else if (discarding) {
      // se ignora hasta el fin de linea
    } else if (lineLen < sizeof(lineBuf) - 1) {
      lineBuf[lineLen++] = c;
    } else {
      discarding = true;
      serialSendError(F("linea demasiado larga"));
    }
  }
  return false;
}

uint8_t serialParseNumbers(const char *s, int *out, uint8_t maxN) {
  uint8_t n = 0;
  const char *p = s;
  while (*p && n < maxN) {
    char *end;
    const double v = strtod(p, &end);
    if (end == p || !isfinite(v)) return 0;
    out[n++] = (int)lround(v);
    p = end;
    while (*p == ' ') p++;
    if (*p == ',') p++;
    else if (*p) return 0;
  }
  return (*p == '\0') ? n : 0;
}

void serialSendAck() {
  Serial.println('K');
}

void serialSendError(const __FlashStringHelper *msg) {
  Serial.print(F("E,"));
  Serial.println(msg);
}
