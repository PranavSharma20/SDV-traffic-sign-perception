"""ROS 2 Jazzy traffic sign perception replay node."""

import json
import os
from pathlib import Path

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose


def resolve_default_asset(rel_path: str, env_var: str = 'SDV_PROJECT_ROOT') -> str:
    """Resolve a repository-relative asset path without machine-specific hardcoded paths."""
    env_root = os.environ.get(env_var)
    candidates = []
    if env_root:
        candidates.append(Path(env_root) / rel_path)

    here = Path(__file__).resolve()
    for parent in here.parents:
        candidates.append(parent / rel_path)

    candidates.append(Path.cwd() / rel_path)

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(candidates[0])


def bbox_xyxy_to_center_size(x1: float, y1: float, x2: float, y2: float):
    """Convert pixel corners (x1, y1, x2, y2) to (cx, cy, width, height)."""
    return (
        float((x1 + x2) / 2.0),
        float((y1 + y2) / 2.0),
        float(max(0.0, x2 - x1)),
        float(max(0.0, y2 - y1)),
    )


class SignPerceptionNode(Node):
    """Publish tracked traffic sign detections (and optional annotated frames) on ROS 2 topics."""

    def __init__(self):
        """Initialize parameters, publishers, video capture, and playback timer."""
        super().__init__('sign_perception_node')

        self.declare_parameter('tracks_json', '')
        self.declare_parameter('video_path', '')
        self.declare_parameter('confirmed_only', True)
        self.declare_parameter('publish_image', False)
        self.declare_parameter('loop', False)
        self.declare_parameter('rate_hz', 24.0)

        tracks_param = str(self.get_parameter('tracks_json').value).strip()
        video_param = str(self.get_parameter('video_path').value).strip()
        tracks_path = (
            tracks_param
            if tracks_param
            else resolve_default_asset('outputs/clip_tracks_1280.json')
        )
        video_path = (
            video_param
            if video_param
            else resolve_default_asset('outputs/clip_y11s_1280_tracked.mp4')
        )
        self.confirmed_only = bool(self.get_parameter('confirmed_only').value)
        self.publish_image = bool(self.get_parameter('publish_image').value)
        self.loop = bool(self.get_parameter('loop').value)
        rate_hz = float(self.get_parameter('rate_hz').value)

        if rate_hz <= 0.0:
            raise ValueError(f'rate_hz must be > 0, got {rate_hz}')
        if not os.path.isfile(tracks_path):
            raise FileNotFoundError(
                f'tracks_json not found: {tracks_path}. '
                'Pass -p tracks_json:=<path> or set SDV_PROJECT_ROOT.'
            )

        with open(tracks_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.frames = data['frames']
        self.total_frames = len(self.frames)
        self.frame_idx = 0

        self.cap = None
        self.bridge = CvBridge()
        if self.publish_image:
            if os.path.isfile(video_path):
                cap = cv2.VideoCapture(video_path)
                if cap.isOpened():
                    self.cap = cap
                else:
                    cap.release()
                    self.get_logger().warning(
                        f'publish_image=True but failed to open video: {video_path}'
                    )
            else:
                self.get_logger().warning(
                    f'publish_image=True but video_path not found: {video_path}. '
                    'Publishing detections without images.'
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
            f'Loaded {self.total_frames} tracked frames from {tracks_path} '
            f'(rate={rate_hz:.1f} Hz, confirmed_only={self.confirmed_only}, loop={self.loop})'
        )
        self.timer = self.create_timer(1.0 / rate_hz, self._publish_next_frame)

    def _publish_next_frame(self):
        if self.frame_idx >= self.total_frames:
            if self.loop:
                self.frame_idx = 0
                if self.cap is not None:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.get_logger().info('Looping dashcam playback from frame 0...')
            else:
                self.get_logger().info(
                    f'Playback complete ({self.total_frames} frames published on '
                    '/sdv/perception/traffic_signs).'
                )
                self.timer.cancel()
                return

        record = self.frames[self.frame_idx]
        now = self.get_clock().now().to_msg()

        msg = Detection2DArray()
        msg.header.stamp = now
        msg.header.frame_id = 'front_dashcam_optical_frame'

        for d in record['detections']:
            if self.confirmed_only and not d.get('confirmed', False):
                continue

            x1, y1, x2, y2 = d['bbox_xyxy']
            cx, cy, sx, sy = bbox_xyxy_to_center_size(x1, y1, x2, y2)
            det = Detection2D()
            det.header = msg.header
            det.id = str(d['track_id'])
            det.bbox.center.position.x = cx
            det.bbox.center.position.y = cy
            det.bbox.center.theta = 0.0
            det.bbox.size_x = sx
            det.bbox.size_y = sy

            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = str(d['class_name'])
            hyp.hypothesis.score = float(d['confidence'])
            det.results.append(hyp)
            msg.detections.append(det)

        self.det_pub.publish(msg)

        if self.cap is not None and self.img_pub is not None:
            ok, frame = self.cap.read()
            if ok:
                small = cv2.resize(frame, (640, 360))
                img_msg = self.bridge.cv2_to_imgmsg(small, encoding='bgr8')
                img_msg.header = msg.header
                self.img_pub.publish(img_msg)

        self.frame_idx += 1

    def destroy_node(self):
        """Release OpenCV capture resources before destroying the ROS node."""
        if self.cap is not None:
            self.cap.release()
        super().destroy_node()


def main(args=None):
    """Run the sign perception replay node."""
    rclpy.init(args=args)
    node = SignPerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
