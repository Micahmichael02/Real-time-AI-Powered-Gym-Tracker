# Real-time AI-Powered Gym Tracker

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv)
![YOLO](https://img.shields.io/badge/YOLO-v2.6-red)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Holistic-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A professional, real-time fitness tracking system using AI pose estimation to count reps, assess form quality, and visualize workout analytics for multiple people simultaneously — all from a webcam or video file.

<p align="center">
  <img src="gif/result1.gif" alt="YOLO pose tracking and rep counting in real time" width="480">
</p>

---

## Projects in This Repo

| File | Description |
|------|-------------|
| [`fitness_tracker.py`](fitness_tracker.py) | Full-featured gym tracker — rep counting, form feedback, multi-person, analytics panel |
| [`pose-estimation-yolo26.py`](pose-estimation-yolo26.py) | Lightweight YOLO pose estimation + object tracking test script |

---

## Features

- **Dual pose-estimation engines** — YOLO pose (default) and MediaPipe Holistic, switchable at runtime
- **9 exercises** with dedicated joint-angle logic and rep state machines
- **Multi-person tracking** — up to 5 people with stable IDs that persist across frames
- **Form quality feedback** — Good / Borderline / Bad color coding per joint, plus coaching tips
- **Real-time analytics panel** — rep count, stage badge, pace (s/rep), angle sparkline, progress bars
- **Angle smoothing** — configurable rolling-average window eliminates jitter
- **Hysteresis state machine** — dead-band logic prevents false rep counts at phase boundaries
- **Multi-person scoreboard** — overlaid rep table when 2+ people are in frame
- **Video recording** — saves annotated output to MP4
- **Webcam or video file** — hot-swap at config time

<p align="center">
  <img src="gif/result2.gif" alt="Multi-person tracking with live analytics panel" width="480">
  <br><em>Multi-person tracking with stable person IDs, per-joint progress bars, and a live angle sparkline</em>
</p>

---

## Architecture Pipeline

```mermaid
flowchart TB
    subgraph IN["Input"]
        A["Video File or Webcam"]
        B["Frame Resize + Preprocess"]
        A --> B
    end

    subgraph POSE["Pose Estimation"]
        C{"Engine"}
        D1["YOLO Pose"]
        D2["MediaPipe Holistic"]
        C --> D1
        C --> D2
    end

    subgraph KIN["Kinematics"]
        E["Keypoints per Person"]
        F["Stable ID Tracking"]
        G["Angle Smoothing"]
        E --> F --> G
    end

    subgraph LOGIC["Workout Logic"]
        H["Joint Angles"]
        I["Rep State Machine"]
        J["Form Quality Rules"]
        H --> I
        H --> J
    end

    subgraph UI["Dashboard Overlay"]
        K["Top Status Bar"]
        L["Analytics Panel"]
        M["Tips + Stage"]
        N["Multi-Person Scoreboard"]
        O["Video Recorder"]
    end

    B --> C
    D1 --> E
    D2 --> E
    G --> H
    I --> L
    J --> L
    G --> N
    B --> K
    L --> O
    N --> O
```

---

## UI Layout

```mermaid
flowchart TB
    subgraph SCREEN["Fitness Tracker UI (Frame)"]
        TOP["Top Status Bar — Mode · Source · Frame · Workout"]
        ROW["Main Canvas"]
        BOT["Bottom Hint Bar — Hotkeys + Form Legend"]
    end

    subgraph ROW
        LEFT["Pose View — Skeleton + Angles + Tips"]
        RIGHT["Analytics Panel — Reps · Stage · Pace · Sparkline"]
        LEFT --> RIGHT
    end

    subgraph OVERLAYS["Overlays"]
        SCORE["Multi-Person Scoreboard (when 2+ people)"]
        REC["REC Indicator (when recording)"]
    end

    TOP --> ROW --> BOT
    SCORE --> LEFT
    REC --> TOP
```

---

## Screenshots

<table>
  <tr>
    <td><img src="img/Screenshot%202026-03-20%20183228.png" alt="Workout analytics UI" width="420"></td>
    <td><img src="img/Screenshot%202026-03-20%20183701.png" alt="Pose tracking and rep count" width="420"></td>
  </tr>
  <tr>
    <td><img src="img/Screenshot%202026-03-20%20184306.png" alt="Multi-person tracking" width="420"></td>
    <td><img src="img/Screenshot%202026-03-20%20184509.png" alt="Form feedback and tips" width="420"></td>
  </tr>
</table>

---

## Installation

```bash
pip install opencv-python mediapipe ultralytics numpy
```

> **Model weights** — the `yolo26n-pose.pt` file is not included in this repo (too large for GitHub). Download it via Ultralytics or train your own.
>
> ```bash
> # Alternative: use a standard YOLO pose model
> pip install ultralytics
> yolo export model=yolov8n-pose.pt   # downloads automatically on first run
> ```

---

## Usage

### 1 — Fitness Tracker (main app)

```bash
python fitness_tracker.py
```

Open `fitness_tracker.py` and edit the **USER CONFIGURATION** block at the top:

```python
SOURCE          = 0                      # 0 = webcam | "path/to/video.mp4"
USE_YOLO        = True                   # enable YOLO pose engine
USE_MEDIAPIPE   = False                  # enable MediaPipe Holistic
YOLO_MODEL      = "yolov8n-pose.pt"     # model weights file
DEFAULT_WORKOUT = 0                      # 0=Deadlift 1=RDL 2=Squat 3=Curl ...
SAVE_OUTPUT     = True                   # save annotated video to OUTPUT_PATH
OUTPUT_PATH     = "output_workout.mp4"
MAX_PERSONS     = 5                      # max simultaneous people tracked
```

### 2 — YOLO Pose Estimation test script

```bash
python pose-estimation-yolo26.py
```

Edit the `model.track(...)` line to point at your video file:

```python
results = model.track("path/to/your/video.mp4", save=True, show=True, persist=True)
```

<p align="center">
  <img src="gif/output_workout.gif" alt="Full annotated workout session output" width="480">
  <br><em>Full annotated workout session — stage detection, form tips, rep counter, and angle trace all live</em>
</p>

---

## Runtime Key Controls

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `R` | Reset all rep counters |
| `W` | Cycle to next workout |
| `Y` | Toggle YOLO engine on/off |
| `M` | Toggle MediaPipe engine on/off |

---

## Supported Exercises

| # | Exercise | Joints Tracked | Direction |
|---|----------|---------------|-----------|
| 0 | Deadlift | Hip | Decrease |
| 1 | Romanian Deadlift | Hip | Decrease |
| 2 | Squat | Knee | Decrease |
| 3 | Bicep Curl | Elbow | Increase |
| 4 | Shoulder Press | Elbow | Increase |
| 5 | Lateral Raise | Elbow | Increase |
| 6 | Lunge | Knee | Decrease |
| 7 | Push-Up | Elbow | Decrease |
| 8 | Hip Thrust | Hip | Increase |

---

## Configuration Reference

All thresholds and visual settings are tunable in the `USER CONFIGURATION` block of `fitness_tracker.py` — no code changes needed outside that section.

| Setting | Default | Description |
|---------|---------|-------------|
| `SMOOTH_WINDOW` | `6` | Rolling-average frames for angle smoothing |
| `YOLO_CONF` | `0.5` | Minimum keypoint confidence for YOLO |
| `MAX_PERSONS` | `5` | Maximum simultaneous people tracked |
| `PANEL_W` | `230` | Width of the right analytics panel (px) |
| `SAVE_OUTPUT` | `True` | Write annotated frames to video |
| `OUTPUT_FPS` | `30` | FPS of saved output video |

---

## Project Structure

```
Real-time-AI-Powered-Gym-Tracker/
├── fitness_tracker.py          # Main application
├── pose-estimation-yolo26.py   # YOLO pose test script
├── gif/                        # Demo GIFs (used in README)
│   ├── result1.gif
│   ├── result2.gif
│   └── output_workout.gif
├── img/                        # Screenshots
│   └── Screenshot *.png
└── README.md
```

> **Not tracked in git** (see `.gitignore`): `*.pt` model weights, `results/` video files, Python cache, virtual environments.

---

## Tech Stack

| Library | Role |
|---------|------|
| [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) | Pose keypoint detection (primary engine) |
| [MediaPipe Holistic](https://google.github.io/mediapipe/solutions/holistic) | Full-body + hands + face (optional engine) |
| [OpenCV](https://opencv.org/) | Video I/O, frame rendering, all UI overlays |
| [NumPy](https://numpy.org/) | Angle math, smoothing, array ops |

---

## Applications

- Real-time rep counting and pacing in the gym
- Form feedback for personal training and coaching
- Multi-person tracking for group classes
- Sports science dataset generation
- Fitness app prototype / research baseline
