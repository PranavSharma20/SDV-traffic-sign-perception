import json
import os
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
from cv_bridge import CvBridge


class SignPerceptionNode(Node):
    def __init__(self):
        super().__init__('sign_perception_node')

        self.declare_parameter(
            'tracks_json',
            '/mnt/c/Users/2005p/sign_project/outputs/clip_tracks_1280.json',
        )
        self.declare_parameter(
            'video_path',
            '/mnt/c/Users/2005p/sign_project/outputs/clip_y11s_1280_tracked.mp4',
        )
        self.declare_parameter('confirmed_only', True)
        self.declare_parameter('publish_image', False)
        self.declare_parameter('loop', False)
        self.declare_parameter('rate_hz', 24.0)

        tracks_path = self.get_parameter('tracks_json').value
        video_path = self.get_parameter('video_path').value
        self.confirmed_only = bool(self.get_parameter('confirmed_only').value)
        self.publish_image = bool(self.get_parameter('publish_image').value)
        self.loop = bool(self.get_parameter('loop').value)
        rate_hz = float(self.get_parameter('rate_hz').value)

        with open(tracks_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.frames = data['frames']
        self.total_frames = len(self.frames)
        self.frame_idx = 0

        self.cap = None
        self.bridge = CvBridge()
        if self.publish_image and os.path.exists(video_path):
            self.cap = cv2.VideoCapture(video_path)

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
                    f'Playback complete ({self.total_frames} frames published on /sdv/perception/traffic_signs).'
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
            det = Detection2D()
            det.header = msg.header
            det.id = str(d['track_id'])
            det.bbox.center.position.x = float((x1 + x2) / 2.0)
            det.bbox.center.position.y = float((y1 + y2) / 2.0)
            det.bbox.center.theta = 0.0
            det.bbox.size_x = float(max(0.0, x2 - x1))
            det.bbox.size_y = float(max(0.0, y2 - y1))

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
        if self.cap is not None:
            self.cap.release()
        super().destroy_node()


def main(args=None):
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
