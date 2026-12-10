# RoadTrace

Real-time road-scene vehicle detection, multi-object tracking (YOLO11 + ByteTrack), motion trajectory rendering, and heuristic proximity/risk scoring with annotated video and structured JSON summaries.

## Overview
RoadTrace processes road and traffic videos to detect road users (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`), maintain persistent track IDs across frames, draw short motion trajectories, and estimate relative proximity and risk levels (`LOW`, `MEDIUM`, `HIGH`). It exports both an annotated `.mp4` video and a `.json` report containing hazard/summary records and runtime/FPS metrics.

## Project Structure
- `tracker_engine.py` — Core YOLO11 detection, ByteTrack tracking, proximity/risk scoring, and OpenCV overlay rendering.
- `rundemo.py` — CLI entry point that reads video frames, runs the tracking engine, writes the annotated video, and saves the JSON summary.

## Setup
Install the required Python packages (`ultralytics`, `opencv-python`, and `numpy`) and place your input video in your project folder.

## Usage
Run the demo script from your project directory with your input video path and desired output path:
```bash
python rundemo.py --input path/to/video.mp4 --output output_roadtrace.mp4
```
![RoadTrace Demo](demo.gif)
