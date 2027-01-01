"""ROS 2 Jazzy live image-topic traffic sign inference node using YOLO/OpenVINO."""

import os

import cv2
from cv_bridge import CvBridge, CvBridgeError
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from sdv_sign_perception.temporal_smoother import RawDetection, TemporalSignTracker


def build_raw_detections(result) -> list[RawDetection]:
    """Extract RawDetection records from a single Ultralytics Results object."""
    if result.boxes is None or len(result.boxes) == 0:
        return []

    boxes_xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    clss = result.boxes.cls.cpu().numpy().astype(int)
    ids = (
        result.boxes.id.cpu().numpy().astype(int)
        if result.boxes.id is not None
        else [-1] * len(clss)
    )

    out = []
    for (x1, y1, x2, y2), conf, raw_cls, tid in zip(boxes_xyxy, confs, clss, ids):
        out.append(
            RawDetection(
                track_id=int(tid),
                class_id=int(raw_cls),
                confidence=float(conf),
                bbox_xyxy=(int(x1), int(y1), int(x2), int(y2)),
            )
        )
    return out


class LiveSignPerceptionNode(Node):
    """Subscribe to sensor_msgs/Image, track traffic signs, and publish Detection2DArray."""

    def __init__(self):
        """Declare parameters, load YOLO/OpenVINO model, and wire ROS 2 pub/sub."""
        super().__init__('live_perception_node')

        self.declare_parameter('weights', '')
        self.declare_parameter('image_topic', '/sdv/camera/image_raw')
        self.declare_parameter('imgsz_h', 768)
        self.declare_parameter('imgsz_w', 1280)
        self.declare_parameter('conf', 0.25)
        self.declare_parameter('iou', 0.50)
        self.declare_parameter('device', 'cpu')
        self.declare_parameter('tracker', 'bytetrack.yaml')
        self.declare_parameter('confirmed_only', True)
        self.declare_parameter('publish_image', False)
        self.declare_parameter('window_size', 7)
        self.declare_parameter('min_hits', 2)
        self.declare_parameter('hysteresis', 0.15)
        self.declare_parameter('frame_id_override', '')

        weights = str(self.get_parameter('weights').value).strip()
        if not weights:
            raise ValueError('Parameter `weights` must be set to a .pt, .onnx, or OpenVINO path.')
        if not os.path.exists(weights):
            raise FileNotFoundError(f'Model weights not found: {weights}')

        self.image_topic = str(self.get_parameter('image_topic').value)
        self.imgsz = (
            int(self.get_parameter('imgsz_h').value),
            int(self.get_parameter('imgsz_w').value),
        )
        self.conf = float(self.get_parameter('conf').value)
        self.iou = float(self.get_parameter('iou').value)
        self.device = str(self.get_parameter('device').value)
        self.tracker = str(self.get_parameter('tracker').value)
        self.confirmed_only = bool(self.get_parameter('confirmed_only').value)
        self.publish_image = bool(self.get_parameter('publish_image').value)
        self.frame_id_override = str(self.get_parameter('frame_id_override').value).strip()

        self.smoother = TemporalSignTracker(
            window_size=int(self.get_parameter('window_size').value),
            min_hits=int(self.get_parameter('min_hits').value),
            weighting='confidence',
            switch_hysteresis=float(self.get_parameter('hysteresis').value),
        )
        self.frame_idx = 0
        self.bridge = CvBridge()

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                'LiveSignPerceptionNode requires ultralytics. '
                'Install with: pip install ultralytics opencv-python-headless'
            ) from exc

        try:
            import tversky_fusion_yolo  # noqa: F401
        except ImportError:
            pass

        task = 'detect' if weights.endswith('.onnx') or os.path.isdir(weights) else None
        self.model = YOLO(weights, task=task) if task else YOLO(weights)

        # Depth-1 drop-oldest QoS prevents latency buildup when camera FPS exceeds CPU FPS
        image_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.img_sub = self.create_subscription(
            Image, self.image_topic, self._on_image, image_qos
        )
        self.det_pub = self.create_publisher(
            Detection2DArray, '/sdv/perception/traffic_signs', 10
        )
        self.img_pub = (
            self.create_publisher(Image, '/sdv/perception/image_annotated', 5)
            if self.publish_image
            else None
        )

        self.get_logger().info(
            f'Live perception ready: weights={weights}, topic={self.image_topic}, '
            f'imgsz={self.imgsz}, device={self.device}'
        )

    def _on_image(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as exc:
            self.get_logger().warning(f'Failed to convert Image message: {exc}')
            return

        results = self.model.track(
            source=frame,
            tracker=self.tracker,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            persist=True,
            verbose=False,
        )
        raw_dets = build_raw_detections(results[0]) if results else []
        smoothed = self.smoother.update(self.frame_idx, raw_dets)
        self.frame_idx += 1

        out_msg = Detection2DArray()
        out_msg.header.stamp = msg.header.stamp
        out_msg.header.frame_id = (
            self.frame_id_override or msg.header.frame_id or 'front_dashcam_optical_frame'
        )

        annotated = frame.copy() if self.img_pub is not None else None
        for sm in smoothed:
            if self.confirmed_only and not sm.confirmed:
                continue

            x1, y1, x2, y2 = sm.bbox_xyxy
            cls_name = str(self.model.names[sm.class_id])

            det = Detection2D()
            det.header = out_msg.header
            det.id = str(sm.track_id)
            det.bbox.center.position.x = float((x1 + x2) / 2.0)
            det.bbox.center.position.y = float((y1 + y2) / 2.0)
            det.bbox.center.theta = 0.0
            det.bbox.size_x = float(max(0.0, x2 - x1))
            det.bbox.size_y = float(max(0.0, y2 - y1))

            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = cls_name
            hyp.hypothesis.score = float(sm.confidence)
            det.results.append(hyp)
            out_msg.detections.append(det)

            if annotated is not None:
                color = (0, 220, 0) if sm.confirmed else (0, 215, 255)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated,
                    f'ID:{sm.track_id} {cls_name} {sm.confidence:.2f}',
                    (x1, max(20, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                    cv2.LINE_AA,
                )

        self.det_pub.publish(out_msg)

        if annotated is not None and self.img_pub is not None:
            small = cv2.resize(annotated, (640, 360))
            img_msg = self.bridge.cv2_to_imgmsg(small, encoding='bgr8')
            img_msg.header = out_msg.header
            self.img_pub.publish(img_msg)


def main(args=None):
    """Run the live traffic sign perception node."""
    rclpy.init(args=args)
    node = LiveSignPerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
