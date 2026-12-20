import json
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray


SIGN_ACTIONS = {
    'speed_limit_20': ('SPEED_CONTROL', 'SET_MAX_SPEED_20_KMH'),
    'speed_limit_30': ('SPEED_CONTROL', 'SET_MAX_SPEED_30_KMH'),
    'speed_limit_50': ('SPEED_CONTROL', 'SET_MAX_SPEED_50_KMH'),
    'speed_limit_60': ('SPEED_CONTROL', 'SET_MAX_SPEED_60_KMH'),
    'speed_limit_70': ('SPEED_CONTROL', 'SET_MAX_SPEED_70_KMH'),
    'speed_limit_80': ('SPEED_CONTROL', 'SET_MAX_SPEED_80_KMH'),
    'speed_limit_100': ('SPEED_CONTROL', 'SET_MAX_SPEED_100_KMH'),
    'speed_limit_120': ('SPEED_CONTROL', 'SET_MAX_SPEED_120_KMH'),
    'stop': ('CRITICAL_STOP', 'COMMAND_FULL_STOP'),
    'give_way': ('YIELD_CONTROL', 'PREPARE_YIELD_INTERSECTION'),
    'no_entry': ('CRITICAL_ALERT', 'BLOCK_ENTRY_WRONG_WAY'),
    'priority_road': ('RIGHT_OF_WAY', 'MAINTAIN_PRIORITY_LANE'),
    'school_crossing': ('CAUTION_VRU', 'REDUCE_SPEED_SCHOOL_ZONE'),
    'pedestrian_crossing': ('CAUTION_VRU', 'REDUCE_SPEED_PEDESTRIAN'),
    'construction': ('CAUTION_HAZARD', 'ENABLE_WORKZONE_CAUTION'),
    'slippery_road': ('CAUTION_HAZARD', 'LIMIT_LATERAL_ACCEL'),
}


class SdvSafetyMonitor(Node):
    def __init__(self):
        super().__init__('sdv_safety_monitor')
        self.declare_parameter('min_confidence', 0.40)
        self.min_conf = float(self.get_parameter('min_confidence').value)

        self.sub = self.create_subscription(
            Detection2DArray,
            '/sdv/perception/traffic_signs',
            self._on_detections,
            10,
        )
        self.advisory_pub = self.create_publisher(
            String, '/sdv/planning/sign_advisory', 10
        )

        self.active_tracks = {}  # track_id -> last reported class_name
        self.frames_rx = 0
        self.advisories_sent = 0
        self.get_logger().info(
            f'SDV Safety Monitor online -> listening on /sdv/perception/traffic_signs (min_conf={self.min_conf:.2f})'
        )

    def _on_detections(self, msg: Detection2DArray):
        self.frames_rx += 1
        for det in msg.detections:
            if not det.results:
                continue
            hyp = det.results[0].hypothesis
            cls_name = hyp.class_id
            score = float(hyp.score)
            tid = det.id

            if score < self.min_conf:
                continue

            # Emit an advisory when a new track is confirmed or its stabilized class updates
            if self.active_tracks.get(tid) == cls_name:
                continue
            self.active_tracks[tid] = cls_name

            category, action = SIGN_ACTIONS.get(cls_name, ('INFO_SIGN', f'LOG_{cls_name.upper()}'))
            advisory = {
                'frame_seq': self.frames_rx,
                'track_id': tid,
                'sign_class': cls_name,
                'confidence': round(score, 3),
                'category': category,
                'action': action,
                'bbox_center_px': [
                    round(det.bbox.center.position.x, 1),
                    round(det.bbox.center.position.y, 1),
                ],
                'bbox_size_px': [
                    round(det.bbox.size_x, 1),
                    round(det.bbox.size_y, 1),
                ],
            }

            out = String()
            out.data = json.dumps(advisory)
            self.advisory_pub.publish(out)
            self.advisories_sent += 1

            self.get_logger().info(
                f'[Frame {self.frames_rx:03d}] Track ID:{tid:<2} | {cls_name:<26} '
                f'({score:.2f}) -> [{category}] {action}'
            )


def main(args=None):
    rclpy.init(args=args)
    node = SdvSafetyMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
