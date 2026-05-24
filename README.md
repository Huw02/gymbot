# CUE — Exercise Form Checker

Real-time exercise form analysis via webcam. MediaPipe BlazePose extracts
33 body landmarks at 30 fps, a rule engine checks angles against thresholds,
and an optional trained ML classifier adds a second opinion. Feedback is
delivered as on-screen cues and optionally as your own recorded voice clips.

Runs fully locally — no video or data ever leaves the machine.

## Supported exercises

| Exercise | Camera position | Primary angle |
|---|---|---|
| Barbell Squat | Side-on | Hip / knee |
| Conventional Deadlift | Side-on | Hip hinge |
| Standing Overhead Press | Side-on | Elbow / shoulder |
| Bench Press | Side-on | Elbow |
| Barbell Row | Side-on | Hip hinge / elbow |
| Bicep Curl | Side-on | Elbow |
| Lateral Raise | Front-on | Arm raise angle |
| Incline Dumbbell Press | Side-on | Elbow |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Web UI (recommended)
python -m src.main web
# → open http://localhost:8000

# CLI (legacy)
python -m src.main run --exercise squat
```

## Docker

```bash
docker compose up --build
# → open http://localhost:8000
```

MediaPipe pose model is downloaded automatically during the Docker build.
Voice clips and trained models persist via volume mounts (`./audio`,
`./models`, `./data`).

## Web UI screens

| Screen | What it does |
|---|---|
| Onboarding | Checks camera + model status |
| Picker | Choose an exercise |
| Live analysis | WebSocket feed — pose skeleton, HUD, floating cue pills, side panel with score/bars/phase/log |
| Summary | Post-set verdict, tempo chart, cue breakdown |
| Voice Studio (`/studio`) | Record your own voice for each feedback cue |

## Architecture

```
Browser webcam (getUserMedia)
    └── JPEG frames over WebSocket (~12 fps)
            └── FastAPI / FrameProcessor
                    ├── MediaPipe BlazePose (pose_landmarker_full.task)
                    │       └── 33 landmarks → angle computation
                    ├── Rule engine (YAML thresholds)
                    └── ML classifier (Random Forest / ONNX, optional)
                            └── JSON response: annotated frame + phase + reps + score + feedback
```

## Data collection and training

```bash
# Collect reps (webcam, saves CSVs under data/processed/<exercise>/)
python -m src.main run --exercise squat --mode collect

# Label collected sessions
python -m src.data.labeler --exercise squat --session data/processed/squat/ --recursive

# Train classifier
python -m src.data.trainer --exercise squat --model-type rf

# Trained model is saved to models/<exercise>_classifier.pkl + .onnx
```

Data collection protocol:
- Camera at hip height, 2–3 m away, side view (front-on for lateral raise)
- Fitted clothing, good lighting, plain background
- 50–100 reps per exercise, mixed good/bad form

## Settings

Edit `config/settings.yaml` to adjust pose model complexity, confidence
thresholds, form score decay, and display options.

Each exercise has its own YAML in `config/exercises/` defining angle
computation, rep detection thresholds, and form rules.

## Tests

```bash
pytest tests/
```

## Voice clips

Record coaching clips in the Voice Studio (`/studio`). Clips are stored as
`.webm` files under `audio/<exercise>/<rule>.webm` and played back
automatically when the corresponding form issue is detected.
