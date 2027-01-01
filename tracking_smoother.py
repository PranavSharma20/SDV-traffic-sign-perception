"""Pure-Python confidence-weighted temporal sign tracker with hysteresis and OOD flagging."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class RawDetection:
    """Single per-frame detector/ByteTrack output before temporal stabilization."""

    track_id: int
    class_id: int
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]


@dataclass(frozen=True)
class SmoothedDetection:
    """Temporally stabilized traffic sign detection."""

    track_id: int
    class_id: int
    raw_class_id: int
    confidence: float
    confirmed: bool
    ood_warning: bool
    bbox_xyxy: tuple[int, int, int, int]


class TemporalSignTracker:
    """Stabilizes per-frame ByteTrack outputs with sliding-window voting and switch hysteresis.

    Setting `weighting="uniform", switch_hysteresis=0.0` matches the original unweighted
    7-frame majority vote used in `run_stage4_local.py`.
    """

    def __init__(
        self,
        window_size: int = 7,
        min_hits: int = 2,
        weighting: Literal["confidence", "uniform"] = "confidence",
        switch_hysteresis: float = 0.15,
        ood_conf_threshold: float = 0.45,
        max_track_age_frames: int | None = 120,
    ):
        if window_size <= 0:
            raise ValueError(f"window_size must be positive, got {window_size}")
        if min_hits <= 0:
            raise ValueError(f"min_hits must be positive, got {min_hits}")
        if weighting not in ("confidence", "uniform"):
            raise ValueError(f"weighting must be 'confidence' or 'uniform', got {weighting!r}")
        if not (0.0 <= switch_hysteresis <= 1.0):
            raise ValueError(f"switch_hysteresis must be in [0.0, 1.0], got {switch_hysteresis}")
        if not (0.0 <= ood_conf_threshold <= 1.0):
            raise ValueError(f"ood_conf_threshold must be in [0.0, 1.0], got {ood_conf_threshold}")
        if max_track_age_frames is not None and max_track_age_frames <= 0:
            raise ValueError(f"max_track_age_frames must be positive or None, got {max_track_age_frames}")

        self.window_size = window_size
        self.min_hits = min_hits
        self.weighting = weighting
        self.switch_hysteresis = switch_hysteresis
        self.ood_conf_threshold = ood_conf_threshold
        self.max_track_age_frames = max_track_age_frames

        self._history: dict[int, deque[tuple[int, float]]] = defaultdict(
            lambda: deque(maxlen=self.window_size)
        )
        self._hits: Counter[int] = Counter()
        self._stable_class: dict[int, int] = {}
        self._last_seen: dict[int, int] = {}

    def reset(self) -> None:
        """Clear all active track state."""
        self._history.clear()
        self._hits.clear()
        self._stable_class.clear()
        self._last_seen.clear()

    @property
    def active_track_count(self) -> int:
        return len(self._last_seen)

    def _evict_stale(self, frame_idx: int) -> None:
        if self.max_track_age_frames is None:
            return
        stale = [
            tid
            for tid, last_frame in self._last_seen.items()
            if frame_idx - last_frame > self.max_track_age_frames
        ]
        for tid in stale:
            self._history.pop(tid, None)
            self._hits.pop(tid, None)
            self._stable_class.pop(tid, None)
            self._last_seen.pop(tid, None)

    def _select_class(self, tid: int, history: deque[tuple[int, float]], confirmed: bool) -> int:
        if self.weighting == "uniform":
            counts = Counter(cls_id for cls_id, _ in history)
            challenger, _ = counts.most_common(1)[0]
            if not confirmed or self.switch_hysteresis == 0.0 or tid not in self._stable_class:
                return challenger
            current = self._stable_class[tid]
            if challenger == current or current not in counts:
                return challenger
            total = sum(counts.values())
            if (counts[challenger] - counts[current]) / total >= self.switch_hysteresis:
                return challenger
            return current

        scores: dict[int, float] = defaultdict(float)
        latest_idx: dict[int, int] = {}
        for idx, (cls_id, conf) in enumerate(history):
            scores[cls_id] += max(0.0, float(conf))
            latest_idx[cls_id] = idx

        challenger = max(scores, key=lambda c: (scores[c], latest_idx[c]))
        if not confirmed or self.switch_hysteresis == 0.0 or tid not in self._stable_class:
            return challenger

        current = self._stable_class[tid]
        if challenger == current or current not in scores:
            return challenger
        total_score = sum(scores.values())
        if total_score <= 0.0:
            return challenger
        if (scores[challenger] - scores[current]) / total_score >= self.switch_hysteresis:
            return challenger
        return current

    def update(self, frame_idx: int, detections: Sequence[RawDetection]) -> list[SmoothedDetection]:
        """Process one frame of detections and return temporally stabilized results."""
        self._evict_stale(frame_idx)
        smoothed: list[SmoothedDetection] = []

        for det in detections:
            tid = int(det.track_id)
            raw_cls = int(det.class_id)
            conf = float(det.confidence)

            if tid < 0:
                smoothed.append(
                    SmoothedDetection(
                        track_id=tid,
                        class_id=raw_cls,
                        raw_class_id=raw_cls,
                        confidence=conf,
                        confirmed=False,
                        ood_warning=False,
                        bbox_xyxy=det.bbox_xyxy,
                    )
                )
                continue

            hist = self._history[tid]
            hist.append((raw_cls, conf))
            self._hits[tid] += 1
            self._last_seen[tid] = frame_idx

            confirmed = self._hits[tid] >= self.min_hits
            stable_cls = self._select_class(tid, hist, confirmed)
            self._stable_class[tid] = stable_cls

            avg_conf = sum(c for _, c in hist) / len(hist)
            ood_warning = confirmed and (avg_conf < self.ood_conf_threshold)

            smoothed.append(
                SmoothedDetection(
                    track_id=tid,
                    class_id=stable_cls,
                    raw_class_id=raw_cls,
                    confidence=conf,
                    confirmed=confirmed,
                    ood_warning=ood_warning,
                    bbox_xyxy=det.bbox_xyxy,
                )
            )

        return smoothed
