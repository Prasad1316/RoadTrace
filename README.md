# LanePulse

Real-time road-scene vehicle detection, multi-object tracking, motion trail rendering, and heuristic proximity/risk scoring with annotated video and structured JSON summaries.

## Overview
LanePulse processes road and traffic videos to detect road users, maintain persistent track IDs across frames, draw short motion trajectories, and estimate relative proximity and risk levels (`LOW`, `MEDIUM`, `HIGH`). It exports both an annotated `.mp4` video and a `.json` report with summary/hazard records and runtime/FPS metrics.

## Project Structure
- `tracker_engine.py` — Core detection, ByteTrack tracking, proximity/risk calculation, and OpenCV overlay rendering.
- `rundemo.py` — CLI entry point that reads video frames, runs the engine, writes the annotated video, and saves the JSON summary.

## Setup
Install the required Python packages (such as `ultralytics`, `opencv-python`, and `numpy`) and place your input video in your project folder.

## Usage
Run the demo script from your project directory with your input video path and desired output paths:
```bash
python rundemo.py --input path/to/video.mp4 --output output_lanepulse.mp4 
```
![LanePulse Demo](demo.gif)
