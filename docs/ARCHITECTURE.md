# Repository architecture

labyrinth-solver/
├── README.md
├── requirements.txt
├── docs/
│   ├── ARCHITECTURE.md             # Repository architecture
│   └── SPEC.md                     # System contract, axis signs, UART & state machine
├── pc_software/
│   ├── config/
│   │   └── settings.yaml           # Camera intrinsics, ArUco, HSV, PID gains & COM settings
│   ├── vision/
│   │   ├── calibration.py          # Lens undistortion & 4-ArUco homography (640x661 px)
│   │   ├── map_builder.py          # 132x128 dilated occupancy grid & goal (runs in INIT)
│   │   └── ball_tracker.py         # Marble centroid (xc, yc) & velocity
│   ├── planning/
│   │   └── astar.py                # A*, waypoints, lookahead & replanning
│   ├── control/
│   │   └── pid.py                  # Decoupled X/Y PID tilt controller (pitch, roll)
│   ├── comms/
│   │   └── serial_bridge.py        # Non-blocking stop-and-wait UART & ACK handling
│   ├── tools/
│   │   ├── calibrate_lens.py       # Offline checkerboard intrinsic lens calibration
│   │   └── colors_tuner.py         # Offline interactive HSV range calibrator
│   ├── tests/
│   │   └── test_calibration.py     # Real-time ArUco homography & undistortion test
│   ├── utils.py                    # Shared helpers (YAML I/O, USB camera setup, HSV mask)
│   └── main.py                     # PC state machine, 30 Hz control loop & visual HUD
└── arduino_firmware/
    ├── settings.h                  # PWM pins, mechanical limits & watchdog timeout
    ├── main.ino                    # Real-time loop, state machine & 250 ms watchdog
    ├── serial.h/.cpp               # Non-blocking <pitch,roll>\n parser & K\n ACK emitter
    └── stewart.h/.cpp              # 6-servo Stewart platform linear mixer (microseconds)