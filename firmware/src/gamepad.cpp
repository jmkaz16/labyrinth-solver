#ifdef ESP32  // the Arduino UNO has no Bluetooth: this file is empty there

#include "gamepad.h"

#include <Ps3Controller.h>

// -----------------------------------------------------------------------------
//  Data from the gamepad. The library calls onData() from the Bluetooth task, so
//  it only copies the data: the servos are always moved from loop().
// -----------------------------------------------------------------------------
struct PadData {
    int8_t lx, ly, rx, ry;
    uint8_t l2, r2;
    uint16_t held;     // buttons down now
    uint16_t pressed;  // buttons that went down since the last read: no press is lost
    uint32_t lastMs;   // 0 = nothing received yet
};

static PadData shared = {};
static portMUX_TYPE lock = portMUX_INITIALIZER_UNLOCKED;

static uint16_t buttonMask(const ps3_button_t& b) {
    const bool down[] = {b.cross, b.circle, b.square, b.triangle, b.l1,     b.r1,    b.l3, b.r3,
                         b.up,    b.right,  b.down,   b.left,     b.start, b.select, b.ps};
    uint16_t mask = 0;
    for (uint8_t i = 0; i < sizeof(down) / sizeof(down[0]); i++)
        if (down[i]) mask |= 1u << i;
    return mask;
}

static void onData() {
    const ps3_t& d = Ps3.data;
    const uint16_t held = buttonMask(d.button);
    portENTER_CRITICAL(&lock);
    shared.lx = d.analog.stick.lx;
    shared.ly = d.analog.stick.ly;
    shared.rx = d.analog.stick.rx;
    shared.ry = d.analog.stick.ry;
    shared.l2 = d.analog.button.l2;
    shared.r2 = d.analog.button.r2;
    shared.pressed |= held & ~shared.held;
    shared.held = held;
    shared.lastMs = millis() | 1;
    portEXIT_CRITICAL(&lock);
}

static PadData readPad() {
    portENTER_CRITICAL(&lock);
    const PadData d = shared;
    shared.pressed = 0;
    portEXIT_CRITICAL(&lock);
    return d;
}

// -----------------------------------------------------------------------------
//  Sequences: the poses of Cross(), Circle()... one per step instead of delay(),
//  so START, SELECT and the PC are always listened to.
// -----------------------------------------------------------------------------
typedef void (Stewart::*Pose)();
static const Pose CROSS[] = {&Stewart::HomePosition, &Stewart::MoveFront, &Stewart::HomePosition,
                             &Stewart::TurnLeft,     &Stewart::HomePosition, &Stewart::MoveBack,
                             &Stewart::HomePosition, &Stewart::TurnRight, nullptr};
static const Pose CIRCLE[] = {&Stewart::Quadrant1, &Stewart::Quadrant2, &Stewart::Quadrant3,
                              &Stewart::Quadrant4, &Stewart::Quadrant1, nullptr};
static const Pose SQUARE[] = {&Stewart::MoveFront, &Stewart::TurnLeft, &Stewart::MoveBack, &Stewart::TurnRight,
                              nullptr};
static const Pose TILT_AROUND[] = {&Stewart::TiltForward, &Stewart::TiltLeft, &Stewart::TiltBack,
                                   &Stewart::TiltRight, nullptr};

static const Pose* sequence = nullptr;  // next pose, or nullptr if none is running
static uint32_t sequenceMs = 0;

// -----------------------------------------------------------------------------
//  Control
// -----------------------------------------------------------------------------
enum Axis : uint8_t { TILT_PITCH, TILT_ROLL, MOVE_PITCH, MOVE_ROLL, TURN, HEIGHT, AXES };
static float now_[AXES] = {};  // applied, in units (-90..90)
static uint8_t level = 1;      // sensitivity: 1 gentle, 2 normal, 3 full
static bool released = false;
static bool begun = false;
static bool wasLinked = false;
static uint32_t updateMs = 0, reportMs = 0, selectMs = 0;

static void flat(Stewart& platform) {
    sequence = nullptr;
    for (float& v : now_) v = 0;
    platform.HomePosition();
}

static float stick(int8_t v) {  // -128..127 -> -1..1, continuous at the edge of the dead zone
    const int a = abs((int)v);
    if (a <= GAMEPAD_DEADZONE) return 0;
    const float x = min(1.0f, (a - GAMEPAD_DEADZONE) / (127.0f - GAMEPAD_DEADZONE));
    return v > 0 ? x : -x;
}

static void setLevel(int value) {
    level = constrain(value, 1, 3);
    Ps3.setPlayer(level);  // shown in the LEDs of the gamepad
}

static bool begin() {
    if (!begun) {
        Ps3.attach(onData);
        begun = Ps3.begin(GAMEPAD_MAC);
    }
    readPad();  // forgets the buttons pressed while it was off
    return begun;
}

static bool isLinked(const PadData& d, uint32_t t) {
    // signed: a packet can arrive after t was read
    return Ps3.isConnected() && d.lastMs != 0 && (int32_t)(t - d.lastMs) < GAMEPAD_SILENT_MS;
}

bool gamepadStart(Stewart& platform) {
    if (!begin()) return false;
    level = 1;  // always starts gentle
    released = false;
    selectMs = 0;
    wasLinked = false;  // shows the level in the LEDs again
    updateMs = reportMs = millis();
    flat(platform);
    return true;
}

void gamepadStop(Stewart& platform) {
    if (!released) flat(platform);
    sequence = nullptr;
}

static void report(Stewart& platform, const PadData& d, bool linked) {
    char line[112];
    int n = snprintf(line, sizeof(line), "@%d,%d,%u,%d,%d,%d,%d,%d,%d,%d,%d", linked, level, d.held, d.lx, d.ly, d.rx,
                     d.ry, d.l2, d.r2, (int)lroundf(now_[TILT_PITCH]), (int)lroundf(now_[TILT_ROLL]));
    for (int s = 1; s <= 6; s++)
        n += snprintf(line + n, sizeof(line) - n, ",%d", released ? -1 : platform.readServo(s));
    Serial.println(line);
}

void gamepadUpdate(Stewart& platform) {
    const uint32_t t = millis();
    if (t - updateMs < GAMEPAD_UPDATE_MS) return;
    const float dt = min(0.1f, (t - updateMs) / 1000.0f);
    updateMs = t;

    PadData d = readPad();
    const bool linked = isLinked(d, t);
    if (!linked) {  // everything at rest: the platform goes back to flat
        d = PadData();
        sequence = nullptr;
    } else if (!wasLinked) {
        setLevel(level);
    }
    wasLinked = linked;

    const auto held = [&](GamepadButton b) { return ((d.held >> b) & 1) != 0; };
    const auto pressed = [&](GamepadButton b) { return ((d.pressed >> b) & 1) != 0; };

    if (pressed(PAD_START)) {
        released = false;
        flat(platform);
    }
    if (!held(PAD_SELECT)) {
        selectMs = t;
    } else if (!released && t - selectMs >= GAMEPAD_RELEASE_MS) {
        released = true;
        sequence = nullptr;
        for (float& v : now_) v = 0;
        platform.off();
    }
    if (pressed(PAD_L3)) setLevel(level - 1);
    if (pressed(PAD_R3)) setLevel(level + 1);

    if (!released) {
        const Pose* chosen = pressed(PAD_CROSS)      ? CROSS
                             : pressed(PAD_CIRCLE)   ? CIRCLE
                             : pressed(PAD_SQUARE)   ? SQUARE
                             : pressed(PAD_TRIANGLE) ? TILT_AROUND
                                                     : nullptr;
        if (chosen && !sequence) {
            sequence = chosen;
            sequenceMs = t - SEQ_DELAY;
        }
        if (sequence) {
            if (t - sequenceMs >= SEQ_DELAY) {
                sequenceMs = t;
                if (*sequence) {
                    (platform.**sequence)();
                    sequence++;
                } else {
                    flat(platform);  // end: the sticks take over again
                }
            }
        } else {
            // same signs as the f/b/l/r and F/B/L/R commands: up = away from the user
            const float k = 30.0f * level;
            float target[AXES];
            target[TILT_PITCH] = k * stick(d.ly) + GAMEPAD_FINE_UNITS * (held(PAD_DOWN) - held(PAD_UP));
            target[TILT_ROLL] = k * stick(d.lx) + GAMEPAD_FINE_UNITS * (held(PAD_RIGHT) - held(PAD_LEFT));
            target[MOVE_PITCH] = k * stick(d.ry);
            target[MOVE_ROLL] = k * stick(d.rx);
            target[TURN] = k * (d.r2 - d.l2) / 255.0f;
            target[HEIGHT] = k * (held(PAD_R1) - held(PAD_L1));
            for (uint8_t i = 0; i < AXES; i++) {
                const float most = GAMEPAD_RATE * dt;
                now_[i] += constrain(constrain(target[i], -90.0f, 90.0f) - now_[i], -most, most);
            }
            platform.poseSmooth(lroundf(now_[TILT_PITCH]), lroundf(now_[TILT_ROLL]), lroundf(now_[MOVE_PITCH]),
                                lroundf(now_[MOVE_ROLL]), lroundf(now_[TURN]), lroundf(now_[HEIGHT]));
        }
    }

    if (t - reportMs >= GAMEPAD_REPORT_MS) {
        reportMs = t;
        report(platform, d, linked);
    }
}

bool gamepadListen() {
    reportMs = millis();
    return begin();
}

void gamepadListenUpdate(Stewart& platform) {
    const uint32_t t = millis();
    if (t - reportMs < GAMEPAD_LISTEN_MS) return;
    reportMs = t;
    PadData d = readPad();
    const bool linked = isLinked(d, t);
    if (!linked) d = PadData();
    d.held |= d.pressed;  // a very short press is reported too
    report(platform, d, linked);
}

#endif  // ESP32
