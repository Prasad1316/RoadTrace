from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO


# COCO class IDs relevant to road/traffic scenes:
# 0: person, 1: bicycle, 2: car, 3: motorcycle, 5: bus, 7: truck
ROAD_CLASS_NAMES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass
class TrackedHazard:
    track_id: int
    label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    bottom_center_norm: tuple[float, float]
    # Higher value (~0.0 to 1.0+) means closer / larger bounding-box footprint in lower frame
    proximity_score: float
    risk_level: str  # "LOW", "MEDIUM", "HIGH"


class LanePulseEngine:
    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        tracker_cfg: str = "bytetrack.yaml",
        conf_threshold: float = 0.25,
        imgsz: int = 640,
    ) -> None:
        self.model_path = model_path
        self.tracker_cfg = tracker_cfg
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.model = YOLO(model_path)
        self.track_history: dict[int, list[tuple[float, float]]] = {}

    def compute_proximity_and_risk(
        self,
        boxes_xyxy: np.ndarray,
        frame_width: int,
        frame_height: int,
    ) -> tuple[np.ndarray, list[str]]:
        """
        Vectorized NumPy heuristic for relative proximity & risk:
        1. Lower y in image (near bottom of frame) -> closer to ego camera on flat road.
        2. Larger box width/area relative to frame -> closer or larger object.
        """
        if boxes_xyxy.size == 0:
            return np.empty((0,), dtype=np.float32), []

        x1 = boxes_xyxy[:, 0]
        y1 = boxes_xyxy[:, 1]
        x2 = boxes_xyxy[:, 2]
        y2 = boxes_xyxy[:, 3]

        box_w = np.maximum(0.0, x2 - x1)
        box_h = np.maximum(0.0, y2 - y1)
        box_area = box_w * box_h
        frame_area = float(max(1, frame_width * frame_height))

        # Normalized bottom-center (where tires/feet touch the road surface)
        bottom_x_norm = ((x1 + x2) * 0.5) / float(max(1, frame_width))
        bottom_y_norm = y2 / float(max(1, frame_height))
        area_ratio = np.sqrt(box_area / frame_area)

        # Combine vertical road position (0=top, 1=bottom) and apparent size
        raw_score = 0.65 * bottom_y_norm + 0.35 * area_ratio
        # Slight boost if object is near central lane corridor (x between 0.25 and 0.75)
        in_center_corridor = (bottom_x_norm >= 0.25) & (bottom_x_norm <= 0.75)
        scores = np.where(in_center_corridor, raw_score * 1.15, raw_score)
        scores = np.clip(scores, 0.0, 1.5).astype(np.float32)

        risk_levels: list[str] = []
        for s, by in zip(scores, bottom_y_norm):
            if s >= 0.85 and by >= 0.65:
                risk_levels.append("HIGH")
            elif s >= 0.60:
                risk_levels.append("MEDIUM")
            else:
                risk_levels.append("LOW")

        return scores, risk_levels

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, list[TrackedHazard]]:
        h, w = frame.shape[:2]
        results = self.model.track(
            frame,
            persist=True,
            tracker=self.tracker_cfg,
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            classes=list(ROAD_CLASS_NAMES.keys()),
            verbose=False,
        )

        annotated = frame.copy()
        hazards: list[TrackedHazard] = []

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return annotated, hazards

        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        ids = (
            boxes.id.cpu().numpy().astype(int)
            if boxes.id is not None
            else np.arange(len(xyxy), dtype=int)
        )

        scores, risk_levels = self.compute_proximity_and_risk(xyxy, w, h)

        for box, conf, cls_id, track_id, score, risk in zip(
            xyxy, confs, clss, ids, scores, risk_levels
        ):
            x1_i, y1_i, x2_i, y2_i = map(int, box)
            bx_norm = float(((box[0] + box[2]) * 0.5) / max(1, w))
            by_norm = float(box[3] / max(1, h))
            label = ROAD_CLASS_NAMES.get(int(cls_id), f"cls_{cls_id}")

            # Store recent trajectory points (bottom center in pixels)
            pt = (int((box[0] + box[2]) * 0.5), int(box[3]))
            hist = self.track_history.setdefault(int(track_id), [])
            hist.append(pt)
            if len(hist) > 20:
                hist.pop(0)

            hazards.append(
                TrackedHazard(
                    track_id=int(track_id),
                    label=label,
                    confidence=round(float(conf), 3),
                    bbox_xyxy=(
                        round(float(box[0]), 1),
                        round(float(box[1]), 1),
                        round(float(box[2]), 1),
                        round(float(box[3]), 1),
                    ),
                    bottom_center_norm=(round(bx_norm, 3), round(by_norm, 3)),
                    proximity_score=round(float(score), 3),
                    risk_level=risk,
                )
            )

            color = (
                (0, 0, 255)
                if risk == "HIGH"
                else (0, 165, 255) if risk == "MEDIUM" else (0, 200, 0)
            )
            cv2.rectangle(annotated, (x1_i, y1_i), (x2_i, y2_i), color, 3)
            tag = f"ID:{track_id} {label} [{risk} {score:.2f}]"
            cv2.putText(
                annotated,
                tag,
                (x1_i, max(20, y1_i - 8)),
                cv2.FONT_HERSHEY_DUPLEX,
                0.55,
                color,
                2,
                lineType=cv2.LINE_AA
            )

            # Draw short motion trail
            if len(hist) >= 2:
                pts_arr = np.array(hist, dtype=np.int32).reshape((-1, 1, 2))
                lineType=cv2.LINE_AA

        return annotated, hazards

    def export_onnx(self, imgsz: int | None = None) -> Path:
        """Exports the loaded YOLO model to ONNX format and returns the output path."""
        target_size = imgsz or self.imgsz
        exported_path = self.model.export(format="onnx", imgsz=target_size)
        return Path(exported_path)

    def benchmark_inference(self, sample_frame: np.ndarray, runs: int = 25) -> dict[str, Any]:
        """Measures average latency and FPS on a single sample frame."""
        # Warm-up run
        _ = self.model.predict(sample_frame, imgsz=self.imgsz, verbose=False)

        t0 = time.perf_counter()
        for _ in range(runs):
            _ = self.model.predict(sample_frame, imgsz=self.imgsz, verbose=False)
        elapsed = time.perf_counter() - t0
        avg_ms = (elapsed / runs) * 1000.0
        fps = runs / max(elapsed, 1e-6)
        return {
            "model": self.model_path,
            "imgsz": self.imgsz,
            "runs": runs,
            "avg_latency_ms": round(avg_ms, 2),
            "approx_fps": round(fps, 2),
        }