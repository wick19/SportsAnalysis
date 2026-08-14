# Sports Video Analysis

Analyze a football video to estimate player–ball interactions and produce an annotated result video. The pipeline combines MediaPipe pose landmarks with YOLOv8 object detection.

## What it does

- Detects the player's left and right foot positions.
- Detects a likely ball position in each frame.
- Counts left- and right-leg touches using foot-to-ball proximity.
- Estimates player velocity between consecutive touches.
- Infers a simple forward/backward ball-motion direction with optical flow.
- Writes an annotated output video with the live measurements.

## How it works

For every frame, MediaPipe estimates the player's pose and YOLOv8 supplies object detections. The script selects a ball candidate, compares its center with each foot, and counts a touch when the selected foot is within a configurable pixel threshold. It then overlays the touch totals, estimated velocity, and motion direction before writing the frame to the output video.

The estimates depend on camera angle, video scale, detection quality, and the `THRESH` and `pixel_to_meter` settings. They are useful for analysis and experimentation, not calibrated physical measurements.

## Project files

| File | Purpose |
| --- | --- |
| `PlayBall_Analysis.py` | Main pipeline with touch-release logic to prevent repeated counts during a single contact. |
| `analysis.py` | Earlier/simpler version of the analysis pipeline. |
| `ProcessedVideo.mp4` | Expected preprocessed input for `PlayBall_Analysis.py`. |
| `AnalysisedVideo.mp4` | Annotated output produced by `PlayBall_Analysis.py`. |

## Setup

Use Python 3.10+ and create an isolated environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install opencv-python mediapipe ultralytics numpy
```

The first run of Ultralytics downloads `yolov8n.pt` if it is not already available. Model weights are excluded from Git because they can be downloaded again.

## Run

1. Place a preprocessed video named `ProcessedVideo.mp4` in the project root.
2. Run the main analysis script:

   ```bash
   python PlayBall_Analysis.py
   ```

3. Open `AnalysisedVideo.mp4` to review the annotations.

For a different filename or location, edit `INPUT_VIDEO` and `OUTPUT_VIDEO` near the top of the script. Tune `THRESH` for the video resolution and `pixel_to_meter` when you have a usable pixel-to-distance calibration.

## Large files and GitHub

Video files are versioned with [Git LFS](https://git-lfs.com/) rather than ordinary Git. This keeps the main repository history small and avoids GitHub's per-file size limit.

Install and enable Git LFS once on your machine:

```bash
brew install git-lfs
git lfs install
```

The repository's `.gitattributes` marks `.mp4` and `.mkv` files for LFS automatically. After installing LFS, re-stage any existing videos so Git replaces their normal Git blobs with LFS pointers before pushing.
