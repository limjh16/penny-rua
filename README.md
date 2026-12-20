# Penny RUA

A robot arm that rides a skateboard and pushes it along.

Type what you want in plain language. Astra turns it into a motion plan, and the arm does the pushing.

## Run

Open `http://<jetson>:8080`, type a mission and press **Start**. Press **STOP** to end it.

Keep people clear of the arm and have someone at the power cutoff.

## Folders

- `jetson-nav/` camera, map and web UI
- `penny-motion/` launchers
- `stream_push.py`, `stream_back.py` forward and backward strokes
- `hardware-state/` arm model and calibration
