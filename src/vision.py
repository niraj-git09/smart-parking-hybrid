"""OpenCV-based bay occupancy detection (Layer 1: Edge Vision).

Implements the three methods evaluated in Section III-B and Table III of the paper:
1. Background subtraction against an empty-lot reference image.
2. Canny edge density inside each bay region of interest (ROI).
3. Combined + brightness fix: corrects global/local illumination using empty road
   reference pixels before combining background subtraction and edge density.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from src.data_generator import (
    LotVisionGeometry,
    build_lot_geometry,
    generate_vision_benchmark_samples,
    render_empty_lot,
)


@dataclass
class BayDetectionResult:
    bay_index: int
    occupied: bool
    confidence: float
    bg_diff: float
    edge_density: float


class OpenCVBayDetector:
    """Detects vacant vs. occupied status for rectangular bay ROIs."""

    def __init__(
        self,
        geometry: LotVisionGeometry | None = None,
        empty_reference: np.ndarray | None = None,
        bg_threshold: float = 16.5,
        edge_threshold: float = 0.055,
        combined_bg_threshold: float = 21.0,
        combined_edge_threshold: float = 0.085,
    ) -> None:
        self.geometry = geometry or build_lot_geometry()
        self.empty_ref = (
            empty_reference.copy()
            if empty_reference is not None
            else render_empty_lot(self.geometry)
        )
        self.empty_gray = cv2.cvtColor(self.empty_ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.bg_threshold = bg_threshold
        self.edge_threshold = edge_threshold
        self.combined_bg_threshold = combined_bg_threshold
        self.combined_edge_threshold = combined_edge_threshold

        rx, ry, rw, rh = self.geometry.road_strip_roi
        self.ref_road_mean = float(np.mean(self.empty_gray[ry : ry + rh, rx : rx + rw]))

    @staticmethod
    def _inner_roi(roi: Tuple[int, int, int, int], margin: int = 8) -> Tuple[int, int, int, int]:
        x, y, w, h = roi
        return x + margin, y + margin, max(4, w - 2 * margin), max(4, h - 2 * margin)

    @staticmethod
    def _road_border_mean(gray_frame: np.ndarray, roi: Tuple[int, int, int, int]) -> float:
        """Sample the outer asphalt ring inside the bay line (outside the car footprint)."""
        x, y, w, h = roi
        patch = gray_frame[y : y + h, x : x + w]
        top = patch[2:6, 4:-4]
        bottom = patch[-6:-2, 4:-4]
        left = patch[4:-4, 2:6]
        right = patch[4:-4, -6:-2]
        ring = np.concatenate([top.ravel(), bottom.ravel(), left.ravel(), right.ravel()])
        return float(np.mean(ring))

    def detect_frame(
        self,
        frame: np.ndarray,
        method: str = "combined",
    ) -> List[BayDetectionResult]:
        """Classify every bay ROI in `frame` using 'bg_sub', 'canny', or 'combined'."""
        if method not in ("bg_sub", "canny", "combined"):
            raise ValueError(f"Unknown detection method: {method}")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # Global road-strip brightness gain (Section III-B)
        rx, ry, rw, rh = self.geometry.road_strip_roi
        cur_road_mean = max(1.0, float(np.mean(gray[ry : ry + rh, rx : rx + rw])))
        global_gain = self.ref_road_mean / cur_road_mean

        results: List[BayDetectionResult] = []
        for idx, roi in enumerate(self.geometry.bay_rois):
            ix, iy, iw, ih = self._inner_roi(roi, margin=8)
            ref_patch = self.empty_gray[iy : iy + ih, ix : ix + iw]
            cur_patch = gray[iy : iy + ih, ix : ix + iw]

            raw_bg_diff = float(np.mean(np.abs(cur_patch - ref_patch)))

            # Canny edge density on the inner patch
            blur = cv2.GaussianBlur(cur_patch.astype(np.uint8), (3, 3), 0)
            edges = cv2.Canny(blur, 45, 130)
            edge_density = float(np.count_nonzero(edges)) / float(edges.size)

            if method == "bg_sub":
                occupied = raw_bg_diff >= self.bg_threshold
                score_ratio = raw_bg_diff / self.bg_threshold
                bg_metric = raw_bg_diff
            elif method == "canny":
                occupied = edge_density >= self.edge_threshold
                score_ratio = edge_density / self.edge_threshold
                bg_metric = raw_bg_diff
            else:
                # Combined + brightness fix: handle both global illumination and diagonal shadows.
                # Normalize using the bay's asphalt border ring and raise BG tolerance slightly
                # for half-shadowed bays while keeping Canny edge detection sensitive to vehicles.
                ref_ring = self._road_border_mean(self.empty_gray, roi)
                cur_ring = max(1.0, self._road_border_mean(gray, roi))
                local_gain = ref_ring / cur_ring
                gain = 0.20 * global_gain + 0.80 * local_gain
                norm_patch = np.clip(cur_patch * gain, 0, 255)

                # Subtract mean residual offset inside the patch to ignore soft shadow gradients
                bg_diff_map = np.abs(norm_patch - ref_patch)
                norm_bg_diff = float(np.percentile(bg_diff_map, 75))
                norm_blur = cv2.GaussianBlur(norm_patch.astype(np.uint8), (3, 3), 0)
                norm_edges = cv2.Canny(norm_blur, 55, 145)
                edge_density = float(np.count_nonzero(norm_edges)) / float(norm_edges.size)

                occupied = (norm_bg_diff >= self.combined_bg_threshold) or (
                    edge_density >= self.combined_edge_threshold
                )
                score_ratio = max(
                    norm_bg_diff / self.combined_bg_threshold,
                    edge_density / self.combined_edge_threshold,
                )
                bg_metric = norm_bg_diff

            # Heuristic margin relative to decision threshold (not a calibrated probability)
            confidence = float(np.clip(0.5 + 0.45 * abs(score_ratio - 1.0), 0.55, 0.999))
            results.append(
                BayDetectionResult(
                    bay_index=idx,
                    occupied=occupied,
                    confidence=round(confidence, 4),
                    bg_diff=round(bg_metric, 2),
                    edge_density=round(edge_density, 4),
                )
            )
        return results

    def annotate_frame(
        self,
        frame: np.ndarray,
        detections: Sequence[BayDetectionResult],
    ) -> np.ndarray:
        """Draw green (vacant) / red (occupied) bounding boxes matching Fig. 4."""
        annotated = frame.copy()
        for det in detections:
            x, y, w, h = self.geometry.bay_rois[det.bay_index]
            color = (40, 45, 220) if det.occupied else (45, 195, 65)  # BGR: red / green
            cv2.rectangle(annotated, (x + 2, y + 2), (x + w - 2, y + h - 2), color, 3)
            label = f"{det.bay_index + 1}:{'OCC' if det.occupied else 'VAC'}"
            cv2.putText(
                annotated,
                label,
                (x + 6, y + h - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return annotated


def run_vision_benchmark(n_frames: int = 200, seed: int = 42) -> Tuple[Dict[str, Dict[str, float]], np.ndarray]:
    """Reproduce Table III (200 frames x 24 bays = 4,800 decisions per condition) & Fig. 4."""
    dataset = generate_vision_benchmark_samples(n_frames=n_frames, seed=seed)
    detector = OpenCVBayDetector()
    methods = ("bg_sub", "canny", "combined")
    display_names = {
        "bg_sub": "Background subtraction",
        "canny": "Edge density (Canny)",
        "combined": "Combined + brightness fix",
    }

    table: Dict[str, Dict[str, float]] = {display_names[m]: {} for m in methods}
    sample_annotated = None

    for cond in ("normal", "light_change", "light_and_shadow"):
        frames_and_masks = dataset[cond]
        for m in methods:
            correct = 0
            total = 0
            for idx, (frame, gt_mask) in enumerate(frames_and_masks):
                preds = detector.detect_frame(frame, method=m)
                pred_mask = np.array([p.occupied for p in preds], dtype=bool)
                correct += int(np.sum(pred_mask == gt_mask))
                total += len(gt_mask)

                if cond == "light_and_shadow" and m == "combined" and idx == 0:
                    sample_annotated = detector.annotate_frame(frame, preds)

            table[display_names[m]][cond] = round(100.0 * correct / total, 1)

    assert sample_annotated is not None
    return table, sample_annotated
