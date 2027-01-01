"""ROS 2 Jazzy ADAS safety advisory monitor node."""

import json

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray

from sdv_sign_perception.safety_rules import SafetyMonitorEngine


def _stamp_to_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


class SdvSafetyMonitor(Node):
    """Consume Detection2DArray tracks and publish deduplicated JSON safety advisories."""

    def __init__(self):
        """Initialize parameters, SafetyMonitorEngine, subscriber, and publisher."""
        super().__init__('sdv_safety_monitor')
        self.declare_parameter('min_confidence', 0.40)
        self.declare_parameter('stale_timeout_sec', 1.5)
        self.min_conf = float(self.get_parameter('min_confidence').value)
        self.stale_timeout_sec = float(self.get_parameter('stale_timeout_sec').value)

        self.engine = SafetyMonitorEngine(
            min_confidence=self.min_conf,
            stale_timeout_sec=self.stale_timeout_sec,
        )

        self.sub = self.create_subscription(
            Detection2DArray,
            '/sdv/perception/traffic_signs',
            self._on_detections,
            10,
        )
        self.advisory_pub = self.create_publisher(
            String, '/sdv/planning/sign_advisory', 10
        )

        self.get_logger().info(
            'SDV Safety Monitor online -> /sdv/perception/traffic_signs '
            f'(min_conf={self.min_conf:.2f}, stale_timeout_sec={self.stale_timeout_sec:.2f})'
        )

    def _on_detections(self, msg: Detection2DArray):
        dets = []
        for det in msg.detections:
            if not det.results:
                continue
            hyp = det.results[0].hypothesis
            dets.append({
                'track_id': det.id,
                'class_name': hyp.class_id,
                'confidence': float(hyp.score),
                'bbox_center_px': [det.bbox.center.position.x, det.bbox.center.position.y],
                'bbox_size_px': [det.bbox.size_x, det.bbox.size_y],
            })

        stamp_ns = _stamp_to_ns(msg.header.stamp)
        advisories = self.engine.process_frame(dets, stamp_ns=stamp_ns)
        for advisory in advisories:
            out = String()
            out.data = json.dumps(advisory)
            self.advisory_pub.publish(out)
            self.get_logger().info(
                f"[Frame {advisory['frame_seq']:03d}] Track ID:{advisory['track_id']:<2} | "
                f"{advisory['sign_class']:<26} ({advisory['confidence']:.2f}) -> "
                f"[{advisory['category']}] {advisory['action']}"
            )


def main(args=None):
    """Run the SDV safety monitor node."""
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
