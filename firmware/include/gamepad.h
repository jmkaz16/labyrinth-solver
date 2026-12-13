// =============================================================================
//  gamepad.h  -  Manual control with a PS3 gamepad over Bluetooth (ESP32 only)
// -----------------------------------------------------------------------------
//  The gamepad is off until the PC asks for it with G1, so everything else works
//  as before. G0, or any other command that moves the platform, gives the
//  control back to the PC.
//  With G2 the gamepad only reports and never moves the servos: the PC decides
//  what to do with it (Versus screen of the GUI), also while it sends <p,r>.
//
//  Controls (drawing: solver/ui/web/img/gamepad.svg)
//    left stick    tilt                     right stick   shift
//    L2 / R2       turn left / right        L1 / R1       lower / raise
//    D-pad         fine tilt                L3 / R3       less / more sensitivity
//    cross, circle, square                  sequences Cross, Circle, Square
//    triangle      sequence TiltRotation
//    START         flat and centred (it also powers released servos)
//    SELECT        hold 1 s: release the servos
//
//  While it is on, the ESP32 sends a line every GAMEPAD_REPORT_MS for the GUI:
//    @<link>,<level>,<buttons>,<lx>,<ly>,<rx>,<ry>,<l2>,<r2>,<pitch>,<roll>,<s1>,...,<s6>
//  link 1 = gamepad connected; level 1-3 = sensitivity; buttons = bit mask (GamepadButton);
//  sticks -128..127, up and left negative; pitch and roll in units (-90..90);
//  s1..s6 = servo angles, -1 if released.
// =============================================================================
#ifndef GAMEPAD_H
#define GAMEPAD_H

#include "stewart.h"

// Bluetooth address stored in the gamepad. The ESP32 takes this address, so the
// gamepad finds it when PS is pressed. Another gamepad has to be paired to it
// once by USB (SixaxisPairTool), or its own address written here.
#define GAMEPAD_MAC "60:f4:94:5c:be:bb"

#define GAMEPAD_DEADZONE 15      // stick rest position is never exactly 0 (-128..127)
#define GAMEPAD_FINE_UNITS 10    // D-pad tilt: about 1 degree
#define GAMEPAD_RATE 260         // fastest change (units per second): avoids jerks
#define GAMEPAD_UPDATE_MS 20     // one servo period
#define GAMEPAD_REPORT_MS 50     // line for the GUI
#define GAMEPAD_LISTEN_MS 20     // the same with G2, where the PC plays with it
#define GAMEPAD_SILENT_MS 500    // without data for this long = connection lost, go flat
#define GAMEPAD_RELEASE_MS 1000  // SELECT held to release the servos

enum GamepadButton : uint8_t {
    PAD_CROSS, PAD_CIRCLE, PAD_SQUARE, PAD_TRIANGLE, PAD_L1, PAD_R1, PAD_L3, PAD_R3,
    PAD_UP, PAD_RIGHT, PAD_DOWN, PAD_LEFT, PAD_START, PAD_SELECT, PAD_PS
};

// G1: starts Bluetooth the first time and levels the platform. False if it failed.
bool gamepadStart(Stewart& platform);

// G0: levels the platform, unless the servos were released.
void gamepadStop(Stewart& platform);

// Every loop() while the gamepad has the control. Never blocks.
void gamepadUpdate(Stewart& platform);

// G2: starts Bluetooth, nothing moves. Then gamepadListenUpdate() in every loop().
bool gamepadListen();
void gamepadListenUpdate(Stewart& platform);

#endif
