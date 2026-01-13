#!/usr/bin/env python3
"""
Human Keypoint Viewpoint Selector (Information Gain / NBV)

This is a rewrite of your script so "information gain" is REAL:
  IG(v) = H(prior) - E_z[ H(posterior | z, v) ]

We model the hidden state x as 2D keypoints for a single person:
  x = [u1,v1,u2,v2,...,uK,vK]   (K keypoints in image coordinates)
Belief: Gaussian N(mu, Sigma)
Measurement z: keypoints detected by a keypoint model, with covariance R that
depends on keypoint confidence. We use a linear measurement model:
  z = I x + noise
=> Posterior covariance: Sigma_post = (Sigma^{-1} + R^{-1})^{-1}
and
  IG = 0.5 * log det(Sigma) - 0.5 * log det(Sigma_post)

We approximate the expected IG by using the current frame's predicted
measurement covariance R(v) as the "view-dependent" measurement quality.
(For linear-Gaussian, posterior cov does not depend on measurement z.)

Keypoints backend:
- Preferred: YOLOv8-pose (ultralytics): supports person pose on COCO keypoints.
- Optional: MediaPipe Pose fallback (if installed).

Usage:
  rosrun detachable_sensors human_keypoint_viewpoint_selector.py _camera_topic:=/camera/color/image_raw
  - Press SPACE to capture a viewpoint
  - Press 'q' or ESC to finish capturing and analyze

Notes:
- This assumes each viewpoint provides a single-frame measurement.
- For multi-frame tracking, you can add a motion model (predict step) between views.

"""

import os
import rospy
import cv2
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
import threading
from datetime import datetime
from collections import namedtuple
from dataclasses import dataclass
from typing import Optional, List, Tuple, Dict

ImageCapture = namedtuple('ImageCapture', ['image', 'timestamp', 'viewpoint_id', 'score', 'metrics'])


# ---------------------------
# Math helpers (Gaussian IG)
# ---------------------------

def symmetrize(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + M.T)

def logdet_spd(M: np.ndarray, eps: float = 1e-9) -> float:
    M = symmetrize(M)
    jitter = eps * np.eye(M.shape[0], dtype=float)
    sign, ld = np.linalg.slogdet(M + jitter)
    if sign <= 0:
        # escalate jitter a few times
        for k in range(1, 7):
            jitter = (10**k) * eps * np.eye(M.shape[0], dtype=float)
            sign, ld = np.linalg.slogdet(M + jitter)
            if sign > 0:
                return float(ld)
        raise ValueError("logdet_spd: matrix not SPD.")
    return float(ld)

def gaussian_info_gain(Sigma_prior: np.ndarray, Sigma_post: np.ndarray) -> float:
    """IG = 0.5 * log det(Sigma_prior) - 0.5 * log det(Sigma_post)"""
    return 0.5 * (logdet_spd(Sigma_prior) - logdet_spd(Sigma_post))

def fuse_covariances_linear_identity(Sigma_prior: np.ndarray, R: np.ndarray) -> np.ndarray:
    """
    For linear measurement model z = I x + noise, posterior covariance is:
      Sigma_post = (Sigma_prior^{-1} + R^{-1})^{-1}
    """
    Sigma_prior = symmetrize(Sigma_prior)
    R = symmetrize(R)
    # Use solve instead of inv when possible
    A = np.linalg.inv(Sigma_prior)
    B = np.linalg.inv(R)
    Sigma_post = np.linalg.inv(A + B)
    return symmetrize(Sigma_post)


# ----------------------------------------
# ROS Camera capture
# ----------------------------------------

class CameraCapture:
    def __init__(self, topic_name="/camera/color/image_raw"):
        self.topic_name = topic_name
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.latest_image = None
        self.latest_timestamp = None
        self.subscriber = rospy.Subscriber(topic_name, Image, self.image_callback, queue_size=1)
        rospy.loginfo(f"Subscribed to camera topic: {topic_name}")

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            with self.lock:
                self.latest_image = cv_image
                self.latest_timestamp = rospy.Time.now()
        except Exception as e:
            rospy.logwarn(f"Error converting image: {e}")

    def get_latest_image(self):
        with self.lock:
            if self.latest_image is not None:
                return self.latest_image.copy(), self.latest_timestamp
            return None, None


# ----------------------------------------
# Keypoint detector abstraction
# ----------------------------------------

@dataclass
class PoseDetection:
    keypoints_xy: np.ndarray      # (K,2) float
    keypoints_conf: np.ndarray    # (K,) float in [0,1]
    bbox_xywh: Optional[Tuple[int,int,int,int]] = None
    overall_conf: float = 0.0

class HumanKeypointDetector:
    """
    Preferred: Ultralytics YOLO pose model (yolov8n-pose.pt).
    Fallback: MediaPipe Pose (if installed).
    """
    def __init__(self, backend: str = "auto"):
        self.backend = backend
        self.model = None
        self.mp_pose = None
        self.detector_type = "NONE"

        if backend in ("auto", "yolo"):
            try:
                from ultralytics import YOLO
                # Use a pose model
                self.model = YOLO("yolov8n-pose.pt")  # downloads if missing
                self.detector_type = "YOLOv8-Pose"
            except Exception as e:
                rospy.logwarn(f"YOLOv8 pose not available: {e}")
                self.model = None

        if self.model is None and backend in ("auto", "mediapipe"):
            try:
                import mediapipe as mp
                self.mp_pose = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=1,
                    enable_segmentation=False,
                    min_detection_confidence=0.3,
                    min_tracking_confidence=0.3,
                )
                self.detector_type = "MediaPipe-Pose"
            except Exception as e:
                rospy.logwarn(f"MediaPipe pose not available: {e}")
                self.mp_pose = None

        if self.model is None and self.mp_pose is None:
            raise RuntimeError("No pose backend available. Install ultralytics (recommended) or mediapipe.")

    def detect(self, image_bgr: np.ndarray) -> Optional[PoseDetection]:
        if self.model is not None:
            return self._detect_yolo(image_bgr)
        return self._detect_mediapipe(image_bgr)

    def _detect_yolo(self, image_bgr: np.ndarray) -> Optional[PoseDetection]:
        # YOLO expects BGR ok. We filter for persons inherently in pose model.
        results = self.model(image_bgr, verbose=False)
        if not results:
            return None

        best = None
        best_score = -1.0
        for r in results:
            if r.keypoints is None:
                continue
            # r.keypoints: (N, K, 3) with (x,y,conf) (ultralytics format)
            kpts = r.keypoints.data
            if kpts is None or kpts.numel() == 0:
                continue
            kpts = kpts.cpu().numpy()  # (N,K,3)
            # For multiple persons, choose highest mean confidence
            for i in range(kpts.shape[0]):
                xy = kpts[i, :, 0:2]
                conf = kpts[i, :, 2]
                mean_conf = float(np.mean(conf))
                if mean_conf > best_score:
                    best_score = mean_conf
                    # bbox if available
                    bbox = None
                    if r.boxes is not None and len(r.boxes) > i:
                        b = r.boxes[i].xyxy[0].cpu().numpy()
                        x1, y1, x2, y2 = b
                        bbox = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
                    best = PoseDetection(keypoints_xy=xy, keypoints_conf=conf, bbox_xywh=bbox, overall_conf=mean_conf)

        return best

    def _detect_mediapipe(self, image_bgr: np.ndarray) -> Optional[PoseDetection]:
        import cv2
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        res = self.mp_pose.process(img_rgb)
        if not res.pose_landmarks:
            return None

        h, w = image_bgr.shape[:2]
        # MediaPipe has 33 landmarks; visibility in [0,1]
        K = len(res.pose_landmarks.landmark)
        xy = np.zeros((K, 2), dtype=float)
        conf = np.zeros((K,), dtype=float)

        for i, lm in enumerate(res.pose_landmarks.landmark):
            xy[i, 0] = lm.x * w
            xy[i, 1] = lm.y * h
            # use visibility as confidence proxy
            conf[i] = float(getattr(lm, "visibility", 0.0))

        mean_conf = float(np.mean(conf))
        return PoseDetection(keypoints_xy=xy, keypoints_conf=conf, bbox_xywh=None, overall_conf=mean_conf)


# ----------------------------------------
# IG scoring over keypoints
# ----------------------------------------

class KeypointIGScorer:
    """
    Maintains a Gaussian belief over keypoints in image coords and computes true IG per frame/view.

    Prior covariance initialization:
      - You can set pixel std per keypoint (e.g., 80 px) or per joint weights.

    Measurement covariance R from detection confidence:
      - Higher confidence => smaller measurement std.
      - If a keypoint is missing/low conf, give it huge variance (almost unobserved).
    """

    def __init__(
        self,
        num_keypoints: int,
        prior_std_px: float = 80.0,
        min_meas_std_px: float = 2.0,
        max_meas_std_px: float = 200.0,
        conf_floor: float = 0.05,
        conf_power: float = 1.5,
    ):
        self.K = int(num_keypoints)
        self.n = 2 * self.K
        self.prior_std_px = float(prior_std_px)
        self.min_meas_std_px = float(min_meas_std_px)
        self.max_meas_std_px = float(max_meas_std_px)
        self.conf_floor = float(conf_floor)
        self.conf_power = float(conf_power)

        # Prior belief (mean will be set after first good detection)
        self.mu = np.zeros((self.n,), dtype=float)
        self.Sigma = np.eye(self.n, dtype=float) * (self.prior_std_px ** 2)
        self.has_init = False

    def _build_R_from_conf(self, conf: np.ndarray) -> np.ndarray:
        """
        Convert per-keypoint confidence into a diagonal measurement covariance R.

        Heuristic:
          sigma_i = clamp( min_meas_std + a * (1/conf^p - 1), [min,max] )
        """
        conf = np.asarray(conf, dtype=float).reshape(-1)
        assert conf.shape[0] == self.K

        c = np.clip(conf, self.conf_floor, 1.0)
        # Map confidence to std: higher conf => smaller std
        # Scale factor: if c=1 -> min_meas_std; if c small -> larger
        sigma = self.min_meas_std_px * (1.0 / (c ** self.conf_power))
        sigma = np.clip(sigma, self.min_meas_std_px, self.max_meas_std_px)

        R = np.zeros((self.n, self.n), dtype=float)
        for i in range(self.K):
            R[2*i, 2*i] = sigma[i] ** 2
            R[2*i+1, 2*i+1] = sigma[i] ** 2
        return R

    def score_view(self, det: PoseDetection) -> Dict:
        """
        Returns metrics including true IG based on covariances.

        If not initialized, we initialize mean to the detected keypoints and keep prior covariance.
        """
        kp_xy = det.keypoints_xy.astype(float)  # (K,2)
        kp_conf = det.keypoints_conf.astype(float)  # (K,)

        if kp_xy.shape[0] != self.K:
            # Different backend could have different K. Re-init to its K if first time.
            if not self.has_init:
                self.__init__(num_keypoints=kp_xy.shape[0], prior_std_px=self.prior_std_px,
                              min_meas_std_px=self.min_meas_std_px, max_meas_std_px=self.max_meas_std_px,
                              conf_floor=self.conf_floor, conf_power=self.conf_power)
                self.K = kp_xy.shape[0]
                self.n = 2 * self.K
            else:
                # If mismatched after init, safest: reject this frame.
                return {"ig": 0.0, "note": "keypoint_count_mismatch"}

        z = kp_xy.reshape(-1)  # (2K,)
        R = self._build_R_from_conf(kp_conf)

        # Initialize mean on first detection
        if not self.has_init:
            self.mu = z.copy()
            self.has_init = True

        Sigma_prior = self.Sigma
        Sigma_post = fuse_covariances_linear_identity(Sigma_prior, R)
        ig = gaussian_info_gain(Sigma_prior, Sigma_post)

        # (Optional) you can update belief after "choosing" a viewpoint. For scoring-only, don't update.
        # Here we do NOT update self.Sigma to keep IG relative to same prior during a capture session.
        # If you want online NBV, you can update after each accepted measurement.

        return {
            "ig": float(ig),
            "mean_conf": float(np.mean(kp_conf)),
            "min_conf": float(np.min(kp_conf)),
            "R_diag_mean": float(np.mean(np.diag(R))),
            "Sigma_logdet": float(logdet_spd(Sigma_prior)),
            "Sigma_post_logdet": float(logdet_spd(Sigma_post)),
            "K": int(self.K),
        }

    def update_belief(self, det: PoseDetection):
        """After selecting a view and accepting measurement, update the belief."""
        kp_xy = det.keypoints_xy.astype(float).reshape(-1)
        R = self._build_R_from_conf(det.keypoints_conf.astype(float))
        # Posterior (identity measurement model)
        Sigma_post = fuse_covariances_linear_identity(self.Sigma, R)
        # Kalman gain for identity H:
        # mu_post = mu + Sigma_post * R^{-1} * (z - mu)  (equivalent)
        invR = np.linalg.inv(R)
        self.mu = self.mu + (Sigma_post @ invR @ (kp_xy - self.mu))
        self.Sigma = Sigma_post


# ----------------------------------------
# Visualization
# ----------------------------------------

def draw_pose_and_info(image: np.ndarray, det: Optional[PoseDetection], ig_metrics: Dict, detector_type: str) -> np.ndarray:
    img = image.copy()
    h, w = img.shape[:2]

    if det is not None:
        # draw bbox
        if det.bbox_xywh is not None:
            x, y, bw, bh = det.bbox_xywh
            cv2.rectangle(img, (x, y), (x + bw, y + bh), (0, 255, 0), 2)

        # draw keypoints
        xy = det.keypoints_xy
        conf = det.keypoints_conf
        for i in range(xy.shape[0]):
            x, y = int(xy[i, 0]), int(xy[i, 1])
            if 0 <= x < w and 0 <= y < h:
                # color intensity based on confidence
                c = float(np.clip(conf[i], 0.0, 1.0))
                # BGR: green-ish
                cv2.circle(img, (x, y), 3, (0, int(255 * c), 0), -1)

    # overlay text
    y0 = 30
    def put(line, y):
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    ig = ig_metrics.get("ig", 0.0) if ig_metrics else 0.0
    mean_conf = ig_metrics.get("mean_conf", 0.0) if ig_metrics else 0.0
    put(f"Detector: {detector_type}", y0); y0 += 28
    put(f"IG (log-det): {ig:.3f}", y0); y0 += 28
    put(f"Mean kpt conf: {mean_conf:.2f}", y0); y0 += 28
    put("SPACE: Capture | Q/ESC: Finish", h - 20)

    return img


# ----------------------------------------
# Main
# ----------------------------------------

def main():
    rospy.init_node('human_keypoint_viewpoint_selector', anonymous=True)

    camera_topic = rospy.get_param("~camera_topic", "/camera/color/image_raw")
    save_dir = rospy.get_param("~save_dir", "human_keypoint_viewpoints")

    os.makedirs(save_dir, exist_ok=True)

    print("=" * 70)
    print("Human Keypoint Viewpoint Selector (TRUE Information Gain)")
    print("=" * 70)
    print(f"Camera topic: {camera_topic}")
    print(f"Save directory: {save_dir}")
    print("Backend: YOLOv8-Pose (preferred) or MediaPipe Pose (fallback)")
    print("=" * 70)
    print("Instructions:")
    print("  - Press SPACE to capture current image")
    print("  - Press 'q' or ESC to finish and analyze")
    print("=" * 70 + "\n")

    camera = CameraCapture(camera_topic)
    detector = HumanKeypointDetector(backend="auto")

    # We need K to init IG scorer; get it from first successful detection.
    ig_scorer: Optional[KeypointIGScorer] = None

    rospy.loginfo("Waiting for camera images...")
    rospy.sleep(1.0)

    captured: List[Tuple[ImageCapture, Dict]] = []
    viewpoint_id = 0

    cv2.namedWindow("Keypoint Viewpoint Selector", cv2.WINDOW_NORMAL)

    try:
        while not rospy.is_shutdown():
            image, _ = camera.get_latest_image()
            if image is None:
                rospy.sleep(0.05)
                continue

            det = detector.detect(image)

            ig_metrics = {"ig": 0.0, "mean_conf": 0.0}
            if det is not None:
                if ig_scorer is None:
                    ig_scorer = KeypointIGScorer(num_keypoints=det.keypoints_xy.shape[0])
                ig_metrics = ig_scorer.score_view(det)

            display = draw_pose_and_info(image, det, ig_metrics, detector.detector_type)
            cv2.imshow("Keypoint Viewpoint Selector", display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(' ') or key == 32:
                if det is None or ig_scorer is None:
                    print("⚠️  No pose detected. Not capturing.")
                    continue

                viewpoint_id += 1
                timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

                # score with IG
                ig_metrics = ig_scorer.score_view(det)
                ig_value = ig_metrics["ig"]

                # Save image (raw)
                filename = os.path.join(save_dir, f"viewpoint_{viewpoint_id:03d}_{timestamp_str}.jpg")
                ok = cv2.imwrite(filename, image)
                if not ok:
                    print(f"⚠️  Failed to write {filename}")

                capture = ImageCapture(
                    image=image.copy(),
                    timestamp=timestamp_str,
                    viewpoint_id=viewpoint_id,
                    score=float(ig_value),
                    metrics={"ig": ig_metrics, "detector": detector.detector_type}
                )
                captured.append((capture, {"ig": ig_metrics, "filename": filename}))

                print(f"✅ Captured viewpoint {viewpoint_id} | IG: {ig_value:.3f} | mean_conf: {ig_metrics.get('mean_conf', 0.0):.2f} | {detector.detector_type}")

            elif key == ord('q') or key == 27:
                print("\nFinished capturing. Analyzing viewpoints...\n")
                break

            rospy.sleep(0.02)

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        cv2.destroyAllWindows()

    if len(captured) == 0:
        print("❌ No images captured. Exiting.")
        return

    # Sort by IG descending
    captured.sort(key=lambda x: x[0].score, reverse=True)

    print("=" * 90)
    print("Viewpoint Analysis Results (TRUE IG over 2D keypoints)")
    print("=" * 90)
    print(f"{'Rank':<6} {'ID':<6} {'IG':<10} {'MeanConf':<10} {'Backend':<14} {'File'}")
    print("-" * 90)

    for rank, (cap, extra) in enumerate(captured, 1):
        ig = cap.score
        mean_conf = cap.metrics["ig"].get("mean_conf", 0.0)
        backend = cap.metrics["detector"]
        print(f"{rank:<6} {cap.viewpoint_id:<6} {ig:<10.3f} {mean_conf:<10.2f} {backend:<14} {extra['filename']}")

    best_cap, best_extra = captured[0]
    print("=" * 90 + "\n")
    print("🏆 BEST VIEWPOINT:")
    print(f"   Viewpoint ID: {best_cap.viewpoint_id}")
    print(f"   IG (log-det): {best_cap.score:.3f}")
    print(f"   Backend: {best_cap.metrics['detector']}")
    print(f"   Saved image: {best_extra['filename']}")

    # Save annotated best
    best_annot = best_cap.image.copy()
    # Redetect for drawing
    best_det = detector.detect(best_cap.image)
    best_metrics = best_cap.metrics["ig"]
    best_annot = draw_pose_and_info(best_cap.image, best_det, best_metrics, detector.detector_type)
    best_filename = os.path.join(save_dir, f"BEST_viewpoint_{best_cap.viewpoint_id:03d}.jpg")
    cv2.imwrite(best_filename, best_annot)
    print(f"   ✅ Best annotated image saved: {best_filename}")

    # Display best
    cv2.namedWindow("Best Viewpoint (IG)", cv2.WINDOW_NORMAL)
    cv2.imshow("Best Viewpoint (IG)", best_annot)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("\n✅ Done.")


if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        pass