"""Pure-Python 43-class GTSDB ADAS safety rules and message-timestamp SafetyMonitorEngine."""

from collections.abc import Sequence


class Severity:
    """Advisory severity levels ordered by safety criticality."""

    INFO = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


# All 43 GTSDB classes -> (category, action, severity, speed_limit_kmh)
# Existing 16 (category, action) pairs are preserved verbatim for bag compatibility.
SIGN_ACTIONS = {
    'speed_limit_20': ('SPEED_CONTROL', 'SET_MAX_SPEED_20_KMH', Severity.HIGH, 20),
    'speed_limit_30': ('SPEED_CONTROL', 'SET_MAX_SPEED_30_KMH', Severity.HIGH, 30),
    'speed_limit_50': ('SPEED_CONTROL', 'SET_MAX_SPEED_50_KMH', Severity.HIGH, 50),
    'speed_limit_60': ('SPEED_CONTROL', 'SET_MAX_SPEED_60_KMH', Severity.HIGH, 60),
    'speed_limit_70': ('SPEED_CONTROL', 'SET_MAX_SPEED_70_KMH', Severity.HIGH, 70),
    'speed_limit_80': ('SPEED_CONTROL', 'SET_MAX_SPEED_80_KMH', Severity.HIGH, 80),
    'end_speed_limit_80': ('SPEED_CONTROL', 'CLEAR_SPEED_LIMIT_80', Severity.MEDIUM, None),
    'speed_limit_100': ('SPEED_CONTROL', 'SET_MAX_SPEED_100_KMH', Severity.HIGH, 100),
    'speed_limit_120': ('SPEED_CONTROL', 'SET_MAX_SPEED_120_KMH', Severity.HIGH, 120),
    'no_overtaking': ('PROHIBITION', 'INHIBIT_OVERTAKING', Severity.HIGH, None),
    'no_overtaking_trucks': ('PROHIBITION', 'INHIBIT_TRUCK_OVERTAKING', Severity.MEDIUM, None),
    'priority_next_intersection': ('RIGHT_OF_WAY', 'PRIORITY_NEXT_JUNCTION', Severity.LOW, None),
    'priority_road': ('RIGHT_OF_WAY', 'MAINTAIN_PRIORITY_LANE', Severity.LOW, None),
    'give_way': ('YIELD_CONTROL', 'PREPARE_YIELD_INTERSECTION', Severity.HIGH, None),
    'stop': ('CRITICAL_STOP', 'COMMAND_FULL_STOP', Severity.CRITICAL, None),
    'no_traffic_both_ways': ('CRITICAL_ALERT', 'BLOCK_ENTRY_CLOSED_ROAD', Severity.CRITICAL, None),
    'no_trucks': ('PROHIBITION', 'RESTRICT_TRUCK_ACCESS', Severity.MEDIUM, None),
    'no_entry': ('CRITICAL_ALERT', 'BLOCK_ENTRY_WRONG_WAY', Severity.CRITICAL, None),
    'danger': ('CAUTION_HAZARD', 'ENABLE_GENERAL_HAZARD_CAUTION', Severity.HIGH, None),
    'bend_left': ('CAUTION_GEOMETRY', 'PREPARE_LEFT_CURVE_SPEED', Severity.MEDIUM, None),
    'bend_right': ('CAUTION_GEOMETRY', 'PREPARE_RIGHT_CURVE_SPEED', Severity.MEDIUM, None),
    'bend': ('CAUTION_GEOMETRY', 'PREPARE_DOUBLE_CURVE_SPEED', Severity.MEDIUM, None),
    'uneven_road': ('CAUTION_HAZARD', 'REDUCE_SPEED_UNEVEN_SURFACE', Severity.MEDIUM, None),
    'slippery_road': ('CAUTION_HAZARD', 'LIMIT_LATERAL_ACCEL', Severity.HIGH, None),
    'road_narrows': ('CAUTION_GEOMETRY', 'MONITOR_LANE_WIDTH_NARROWING', Severity.MEDIUM, None),
    'construction': ('CAUTION_HAZARD', 'ENABLE_WORKZONE_CAUTION', Severity.HIGH, None),
    'traffic_signal': ('CAUTION_CONTROL', 'PREPARE_TRAFFIC_SIGNAL', Severity.HIGH, None),
    'pedestrian_crossing': ('CAUTION_VRU', 'REDUCE_SPEED_PEDESTRIAN', Severity.HIGH, None),
    'school_crossing': ('CAUTION_VRU', 'REDUCE_SPEED_SCHOOL_ZONE', Severity.HIGH, None),
    'cycles_crossing': ('CAUTION_VRU', 'WATCH_CYCLIST_CROSSING', Severity.HIGH, None),
    'snow': ('CAUTION_HAZARD', 'ENABLE_ICE_SNOW_TRACTION', Severity.HIGH, None),
    'animals': ('CAUTION_VRU', 'WATCH_ANIMAL_CROSSING', Severity.HIGH, None),
    'end_restrictions': ('SPEED_CONTROL', 'CLEAR_ALL_RESTRICTIONS', Severity.LOW, None),
    'go_right': ('LANE_GUIDANCE', 'MANDATORY_TURN_RIGHT', Severity.MEDIUM, None),
    'go_left': ('LANE_GUIDANCE', 'MANDATORY_TURN_LEFT', Severity.MEDIUM, None),
    'go_straight': ('LANE_GUIDANCE', 'MANDATORY_GO_STRAIGHT', Severity.LOW, None),
    'go_right_or_straight': ('LANE_GUIDANCE', 'MANDATORY_RIGHT_OR_STRAIGHT', Severity.LOW, None),
    'go_left_or_straight': ('LANE_GUIDANCE', 'MANDATORY_LEFT_OR_STRAIGHT', Severity.LOW, None),
    'keep_right': ('LANE_GUIDANCE', 'KEEP_RIGHT_OF_OBSTACLE', Severity.MEDIUM, None),
    'keep_left': ('LANE_GUIDANCE', 'KEEP_LEFT_OF_OBSTACLE', Severity.MEDIUM, None),
    'roundabout': ('LANE_GUIDANCE', 'PREPARE_ROUNDABOUT_ENTRY', Severity.MEDIUM, None),
    'end_no_overtaking': ('PROHIBITION', 'CLEAR_NO_OVERTAKING', Severity.LOW, None),
    'end_no_overtaking_trucks': ('PROHIBITION', 'CLEAR_NO_OVERTAKING_TRUCKS', Severity.LOW, None),
}

CLEAR_SPEED_LIMIT_CLASSES = frozenset({'end_speed_limit_80', 'end_restrictions'})


class SafetyMonitorEngine:
    """Deduplicating ADAS advisory engine with message-timestamp TTL and loop-rewind reset."""

    def __init__(self, min_confidence: float = 0.40, stale_timeout_sec: float = 1.5):
        """Initialize confidence threshold and message-timestamp TTL (seconds)."""
        if not (0.0 <= min_confidence <= 1.0):
            raise ValueError(f'min_confidence must be in [0.0, 1.0], got {min_confidence}')
        if stale_timeout_sec < 0.0:
            raise ValueError(f'stale_timeout_sec must be >= 0.0, got {stale_timeout_sec}')

        self.min_conf = float(min_confidence)
        self.stale_timeout_ns = int(round(float(stale_timeout_sec) * 1e9))
        self.active_tracks = {}  # track_id -> (last_class_name, last_stamp_ns)
        self.last_stamp_ns = None
        self.current_speed_limit_kmh = None
        self.frames_rx = 0
        self.advisories_sent = 0

    def reset(self):
        """Clear active track deduplication state."""
        self.active_tracks.clear()
        self.current_speed_limit_kmh = None

    def _evict_stale(self, stamp_ns: int):
        if self.stale_timeout_ns <= 0:
            return
        stale_ids = [
            tid
            for tid, (_, last_seen_ns) in self.active_tracks.items()
            if (stamp_ns - last_seen_ns) > self.stale_timeout_ns
        ]
        for tid in stale_ids:
            del self.active_tracks[tid]

    def process_frame(self, detections: Sequence[dict], stamp_ns: int | None = None) -> list[dict]:
        """Process one Detection2DArray payload and return advisory JSON dicts.

        Each detection dict must contain:
          - track_id (str)
          - class_name (str)
          - confidence (float)
          - bbox_center_px ([float, float])
          - bbox_size_px ([float, float])

        TTL eviction and loop-rewind resets are driven strictly by `stamp_ns`
        (from `msg.header.stamp`), never wall-clock time.
        """
        self.frames_rx += 1

        if stamp_ns is not None:
            if self.last_stamp_ns is not None and stamp_ns < self.last_stamp_ns:
                self.reset()
            else:
                self._evict_stale(stamp_ns)
            self.last_stamp_ns = stamp_ns

        advisories = []
        for det in detections:
            cls_name = str(det['class_name'])
            score = float(det['confidence'])
            tid = str(det['track_id'])

            if score < self.min_conf:
                continue

            prev = self.active_tracks.get(tid)
            if stamp_ns is not None:
                self.active_tracks[tid] = (cls_name, stamp_ns)
            else:
                self.active_tracks[tid] = (cls_name, 0)

            if prev is not None and prev[0] == cls_name:
                continue

            category, action, severity, speed_limit_kmh = SIGN_ACTIONS.get(
                cls_name,
                ('INFO_SIGN', f'LOG_{cls_name.upper()}', Severity.INFO, None),
            )
            if speed_limit_kmh is not None:
                self.current_speed_limit_kmh = speed_limit_kmh
            elif cls_name in CLEAR_SPEED_LIMIT_CLASSES:
                self.current_speed_limit_kmh = None

            cx, cy = det['bbox_center_px']
            sx, sy = det['bbox_size_px']
            advisory = {
                'frame_seq': self.frames_rx,
                'track_id': tid,
                'sign_class': cls_name,
                'confidence': round(score, 3),
                'category': category,
                'action': action,
                'bbox_center_px': [round(float(cx), 1), round(float(cy), 1)],
                'bbox_size_px': [round(float(sx), 1), round(float(sy), 1)],
                'severity': severity,
                'speed_limit_kmh': speed_limit_kmh,
            }
            advisories.append(advisory)
            self.advisories_sent += 1

        return advisories
