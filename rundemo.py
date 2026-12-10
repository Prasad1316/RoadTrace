from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2

from tracker_engine import LanePulseEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="LanePulse CV Tracking Prototype")
    parser.add_argument("--source", required=True, help="Path to input video file")
    parser.add_argument("--output", default="output_lanepulse.mp4", help="Output video path")
    parser.add_argument("--summary", default="summary_lanepulse.json", help="JSON log path")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO weights path")
    parser.add_argument("--export-onnx", action="store_true", help="Export model to ONNX")
    parser.add_argument("--benchmark", action="store_true", help="Run FPS benchmark on frame 1")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.output, fourcc, fps_in, (width, height))

    engine = LanePulseEngine(model_path=args.model)

    frame_logs: list[dict] = []
    frame_idx = 0
    bench_result = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx == 0 and args.benchmark:
            bench_result = engine.benchmark_inference(frame)

        annotated, hazards = engine.process_frame(frame)
        writer.write(annotated)

        frame_logs.append(
            {
                "frame": frame_idx,
                "hazards": [asdict(h) for h in hazards],
            }
        )
        frame_idx += 1

    cap.release()
    writer.release()

    onnx_path = str(engine.export_onnx()) if args.export_onnx else None

    report = {
        "source": args.source,
        "output_video": str(Path(args.output).resolve()),
        "total_frames": frame_idx,
        "benchmark": bench_result,
        "onnx_exported": onnx_path,
        "frames": frame_logs,
    }
    Path(args.summary).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Done. Processed {frame_idx} frames -> {args.output}")
    if bench_result:
        print("Benchmark:", bench_result)


if __name__ == "__main__":
    main()