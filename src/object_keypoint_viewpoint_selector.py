#!/usr/bin/env python3
"""
Generic Object Keypoint Viewpoint Selector (Information Gain / NBV)

Generalized version that works with ANY object class using information-theoretic metrics.

For objects with keypoints (humans, animals, etc.):
  - Uses keypoint detection and computes true IG: IG = 0.5 * log det(Sigma_prior) - 0.5 * log det(Sigma_post)
  - Models uncertainty in keypoint positions

For objects without keypoints (chairs, bottles, etc.):
  - Uses bounding box + detection confidence to estimate uncertainty
  - Computes IG based on bounding box uncertainty reduction

Keypoint backends:
- Humans: YOLOv8-pose or MediaPipe Pose
- Other objects: Bounding box uncertainty (can be extended with object-specific keypoint models)

Usage:
  rosrun detachable_sensors object_keypoint_viewpoint_selector.py _object_class:=person
  rosrun detachable_sensors object_keypoint_viewpoint_selector.py _object_class:=chair
  - Press SPACE to capture a viewpoint
  - Press 'q' or ESC to finish capturing and analyze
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

# COCO class names
COCO_CLASSES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane', 5: 'bus',
    6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light', 10: 'fire hydrant',
    11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird', 15: 'cat',
    16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow', 20: 'elephant', 21: 'bear',
    22: 'zebra', 23: 'giraffe', 24: 'backpack', 25: 'umbrella', 26: 'handbag',
    27: 'tie', 28: 'suitcase', 29: 'frisbee', 30: 'skis', 31: 'snowboard',
    32: 'sports ball', 33: 'kite', 34: 'baseball bat', 35: 'baseball glove',
    36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle',
    40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon',
    45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange',
    50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut',
    55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed',
    60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse',
    65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave', 69: 'oven',
    70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book', 74: 'clock',
    75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush'
}

CLASS_NAME_TO_ID = {v: k for k, v in COCO_CLASSES.items()}

# Objects that support keypoint detection
KEYPOINT_OBJECTS = {'person'}  # Can be extended with animal pose models, etc.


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
    """For linear measurement model z = I x + noise"""
    Sigma_prior = symmetrize(Sigma_prior)
    R = symmetrize(R)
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
# Detection abstractions
# ----------------------------------------

@dataclass
class KeypointDetection:
    """For objects with keypoints (e.g., person pose)"""
    keypoints_xy: np.ndarray      # (K,2) float
    keypoints_conf: np.ndarray    # (K,) float in [0,1]
    bbox_xywh: Optional[Tuple[int,int,int,int]] = None
    overall_conf: float = 0.0

@dataclass
class BoundingBoxDetection:
    """For objects without keypoints (e.g., chair, bottle)"""
    bbox_xywh: Tuple[int,int,int,int]  # (x, y, w, h)
    confidence: float
    class_id: int


# ----------------------------------------
# Detector abstraction
# ----------------------------------------

class GenericObjectDetector:
    """
    Detects objects with keypoints (person) or bounding boxes (other objects).
    """
    def __init__(self, object_class_name: str = "person"):
        self.object_class_name = object_class_name.lower()
        self.target_class_id = CLASS_NAME_TO_ID.get(self.object_class_name, 0)
        self.has_keypoints = self.object_class_name in KEYPOINT_OBJECTS
        
        self.yolo_model = None
        self.yolo_pose_model = None
        self.mp_pose = None
        self.detector_type = "NONE"
        
        # For keypoint objects (person), try pose models
        if self.has_keypoints:
            try:
                from ultralytics import YOLO
                # Try pose model first
                model_path = os.path.join(os.path.dirname(__file__), 'yolov8n-pose.pt')
                if os.path.exists(model_path):
                    self.yolo_pose_model = YOLO(model_path)
                else:
                    self.yolo_pose_model = YOLO('yolov8n-pose.pt')
                self.detector_type = "YOLOv8-Pose"
                print(f"✅ Loaded YOLOv8-Pose for {object_class_name}")
            except Exception as e:
                rospy.logwarn(f"YOLOv8 pose not available: {e}")
                # Try MediaPipe for person
                if self.object_class_name == "person":
                    try:
                        import mediapipe as mp
                        self.mp_pose = mp.solutions.pose.Pose(
                            static_image_mode=False,
                            model_complexity=1,
                            enable_segmentation=False,
                            min_detection_confidence=0.3,
                        )
                        self.detector_type = "MediaPipe-Pose"
                        print(f"✅ Loaded MediaPipe-Pose for {object_class_name}")
                    except Exception as e2:
                        rospy.logwarn(f"MediaPipe pose not available: {e2}")
        
        # For all objects, load regular YOLO for bounding box detection
        try:
            from ultralytics import YOLO
            model_path = os.path.join(os.path.dirname(__file__), 'yolov9t.pt')
            if os.path.exists(model_path):
                self.yolo_model = YOLO(model_path)
            else:
                self.yolo_model = YOLO('yolov8n.pt')
            if self.detector_type == "NONE":
                self.detector_type = "YOLOv8"
                print(f"✅ Loaded YOLOv8 for {object_class_name} detection")
        except Exception as e:
            rospy.logwarn(f"YOLO not available: {e}")
        
        if self.detector_type == "NONE":
            raise RuntimeError(f"No detector available for {object_class_name}")
    
    def detect(self, image_bgr: np.ndarray):
        """Detect object - returns KeypointDetection or BoundingBoxDetection"""
        if self.has_keypoints and self.yolo_pose_model is not None:
            return self._detect_keypoints_yolo(image_bgr)
        elif self.has_keypoints and self.mp_pose is not None:
            return self._detect_keypoints_mediapipe(image_bgr)
        else:
            return self._detect_bbox_yolo(image_bgr)
    
    def _detect_keypoints_yolo(self, image_bgr: np.ndarray) -> Optional[KeypointDetection]:
        """Detect keypoints using YOLOv8-pose"""
        results = self.yolo_pose_model(image_bgr, verbose=False)
        if not results:
            return None
        
        best = None
        best_score = -1.0
        for r in results:
            if r.keypoints is None:
                continue
            kpts = r.keypoints.data
            if kpts is None or kpts.numel() == 0:
                continue
            kpts = kpts.cpu().numpy()  # (N,K,3)
            
            for i in range(kpts.shape[0]):
                xy = kpts[i, :, 0:2]
                conf = kpts[i, :, 2]
                mean_conf = float(np.mean(conf))
                if mean_conf > best_score:
                    best_score = mean_conf
                    bbox = None
                    if r.boxes is not None and len(r.boxes) > i:
                        b = r.boxes[i].xyxy[0].cpu().numpy()
                        x1, y1, x2, y2 = b
                        bbox = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
                    best = KeypointDetection(keypoints_xy=xy, keypoints_conf=conf, 
                                            bbox_xywh=bbox, overall_conf=mean_conf)
        return best
    
    def _detect_keypoints_mediapipe(self, image_bgr: np.ndarray) -> Optional[KeypointDetection]:
        """Detect keypoints using MediaPipe (person only)"""
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        res = self.mp_pose.process(img_rgb)
        if not res.pose_landmarks:
            return None
        
        h, w = image_bgr.shape[:2]
        K = len(res.pose_landmarks.landmark)
        xy = np.zeros((K, 2), dtype=float)
        conf = np.zeros((K,), dtype=float)
        
        for i, lm in enumerate(res.pose_landmarks.landmark):
            xy[i, 0] = lm.x * w
            xy[i, 1] = lm.y * h
            conf[i] = float(getattr(lm, "visibility", 0.0))
        
        mean_conf = float(np.mean(conf))
        return KeypointDetection(keypoints_xy=xy, keypoints_conf=conf, 
                                bbox_xywh=None, overall_conf=mean_conf)
    
    def _detect_bbox_yolo(self, image_bgr: np.ndarray) -> Optional[BoundingBoxDetection]:
        """Detect bounding box using YOLO"""
        results = self.yolo_model(image_bgr, classes=[self.target_class_id], verbose=False)
        if not results:
            return None
        
        best = None
        best_conf = -1.0
        for r in results:
            if r.boxes is None:
                continue
            boxes = r.boxes
            for box in boxes:
                confidence = float(box.conf[0].cpu().numpy())
                if confidence > best_conf:
                    best_conf = confidence
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    w = int(x2 - x1)
                    h = int(y2 - y1)
                    best = BoundingBoxDetection(
                        bbox_xywh=(int(x1), int(y1), w, h),
                        confidence=confidence,
                        class_id=self.target_class_id
                    )
        return best


# ----------------------------------------
# IG scoring (generalized)
# ----------------------------------------

class ObjectIGScorer:
    """
    Computes information gain for any object type.
    - Keypoint objects: Uses keypoint uncertainty
    - BBox objects: Uses bounding box uncertainty
    """
    
    def __init__(
        self,
        object_type: str,  # "keypoint" or "bbox"
        num_keypoints: int = 17,  # For keypoint objects
        prior_std_px: float = 80.0,
        min_meas_std_px: float = 2.0,
        max_meas_std_px: float = 200.0,
        conf_floor: float = 0.05,
        conf_power: float = 1.5,
    ):
        self.object_type = object_type
        self.K = int(num_keypoints) if object_type == "keypoint" else 4  # 4 for bbox (x,y,w,h)
        self.n = 2 * self.K if object_type == "keypoint" else 4
        self.prior_std_px = float(prior_std_px)
        self.min_meas_std_px = float(min_meas_std_px)
        self.max_meas_std_px = float(max_meas_std_px)
        self.conf_floor = float(conf_floor)
        self.conf_power = float(conf_power)
        
        # Prior belief
        self.mu = np.zeros((self.n,), dtype=float)
        self.Sigma = np.eye(self.n, dtype=float) * (self.prior_std_px ** 2)
        self.has_init = False
    
    def _build_R_from_conf_keypoint(self, conf: np.ndarray) -> np.ndarray:
        """Build measurement covariance from keypoint confidences"""
        conf = np.asarray(conf, dtype=float).reshape(-1)
        assert conf.shape[0] == self.K
        
        c = np.clip(conf, self.conf_floor, 1.0)
        sigma = self.min_meas_std_px * (1.0 / (c ** self.conf_power))
        sigma = np.clip(sigma, self.min_meas_std_px, self.max_meas_std_px)
        
        R = np.zeros((self.n, self.n), dtype=float)
        for i in range(self.K):
            R[2*i, 2*i] = sigma[i] ** 2
            R[2*i+1, 2*i+1] = sigma[i] ** 2
        return R
    
    def _build_R_from_conf_bbox(self, confidence: float, bbox_size: Tuple[int, int]) -> np.ndarray:
        """Build measurement covariance from bbox confidence and size"""
        # Higher confidence = smaller uncertainty
        # Larger bbox = more reliable (closer object)
        w, h = bbox_size
        bbox_area = w * h
        
        # Base uncertainty scales inversely with confidence
        base_std = self.min_meas_std_px + (self.max_meas_std_px - self.min_meas_std_px) * (1.0 - confidence)
        
        # Scale by bbox size (larger = more reliable)
        # Normalize: typical bbox is 1000-50000 pixels
        size_factor = min(bbox_area / 50000.0, 1.0)
        std = base_std * (1.0 - 0.5 * size_factor)  # Reduce uncertainty for larger boxes
        
        # For bbox: [x, y, w, h]
        # x,y have similar uncertainty, w,h have similar uncertainty
        R = np.diag([std**2, std**2, (std*1.5)**2, (std*1.5)**2])
        return R
    
    def score_view(self, detection) -> Dict:
        """
        Score a view based on detection.
        This computes IG relative to current prior (which updates after each capture).
        """
        if self.object_type == "keypoint":
            if not isinstance(detection, KeypointDetection):
                return {"ig": 0.0, "note": "wrong_detection_type"}
            
            kp_xy = detection.keypoints_xy.astype(float)
            kp_conf = detection.keypoints_conf.astype(float)
            
            if kp_xy.shape[0] != self.K:
                if not self.has_init:
                    # Re-init to match
                    self.__init__(object_type="keypoint", num_keypoints=kp_xy.shape[0],
                                  prior_std_px=self.prior_std_px,
                                  min_meas_std_px=self.min_meas_std_px,
                                  max_meas_std_px=self.max_meas_std_px,
                                  conf_floor=self.conf_floor, conf_power=self.conf_power)
                    self.K = kp_xy.shape[0]
                    self.n = 2 * self.K
                else:
                    return {"ig": 0.0, "note": "keypoint_count_mismatch"}
            
            z = kp_xy.reshape(-1)
            R = self._build_R_from_conf_keypoint(kp_conf)
            
        else:  # bbox
            if not isinstance(detection, BoundingBoxDetection):
                return {"ig": 0.0, "note": "wrong_detection_type"}
            
            x, y, w, h = detection.bbox_xywh
            z = np.array([x + w/2, y + h/2, w, h], dtype=float)  # center + size
            R = self._build_R_from_conf_bbox(detection.confidence, (w, h))
        
        # Initialize mean on first detection
        if not self.has_init:
            self.mu = z.copy()
            self.has_init = True
        
        Sigma_prior = self.Sigma
        Sigma_post = fuse_covariances_linear_identity(Sigma_prior, R)
        ig = gaussian_info_gain(Sigma_prior, Sigma_post)
        
        return {
            "ig": float(ig),
            "mean_conf": float(np.mean(kp_conf) if self.object_type == "keypoint" else detection.confidence),
            "R_diag_mean": float(np.mean(np.diag(R))),
            "Sigma_logdet": float(logdet_spd(Sigma_prior)),
            "Sigma_post_logdet": float(logdet_spd(Sigma_post)),
        }
    
    def update_belief(self, detection):
        """
        Update belief after accepting a measurement (sequential NBV).
        This makes the system adaptive: each capture reduces uncertainty,
        and subsequent captures are evaluated relative to the updated prior.
        
        For keypoint objects: Updates keypoint positions
        For bbox objects: Updates bbox center and size
        """
        if self.object_type == "keypoint":
            if not isinstance(detection, KeypointDetection):
                return
            
            kp_xy = detection.keypoints_xy.astype(float)
            kp_conf = detection.keypoints_conf.astype(float)
            
            if kp_xy.shape[0] != self.K:
                return  # Mismatch
            
            z = kp_xy.reshape(-1)
            R = self._build_R_from_conf_keypoint(kp_conf)
            
        else:  # bbox
            if not isinstance(detection, BoundingBoxDetection):
                return
            
            x, y, w, h = detection.bbox_xywh
            z = np.array([x + w/2, y + h/2, w, h], dtype=float)
            R = self._build_R_from_conf_bbox(detection.confidence, (w, h))
        
        # Initialize mean on first update if not done
        if not self.has_init:
            self.mu = z.copy()
            self.has_init = True
        
        # Compute posterior covariance
        Sigma_post = fuse_covariances_linear_identity(self.Sigma, R)
        
        # Kalman update for mean (identity measurement model H = I)
        # mu_post = mu + Sigma_post * R^{-1} * (z - mu)
        invR = np.linalg.inv(R)
        self.mu = self.mu + (Sigma_post @ invR @ (z - self.mu))
        
        # Update covariance
        self.Sigma = Sigma_post


# ----------------------------------------
# Visualization
# ----------------------------------------

def draw_detection_and_info(image: np.ndarray, detection, ig_metrics: Dict, 
                           detector_type: str, object_class: str) -> np.ndarray:
    img = image.copy()
    h, w = img.shape[:2]
    
    if isinstance(detection, KeypointDetection):
        # Draw bbox
        if detection.bbox_xywh is not None:
            x, y, bw, bh = detection.bbox_xywh
            cv2.rectangle(img, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        
        # Draw keypoints
        xy = detection.keypoints_xy
        conf = detection.keypoints_conf
        for i in range(xy.shape[0]):
            x, y = int(xy[i, 0]), int(xy[i, 1])
            if 0 <= x < w and 0 <= y < h:
                c = float(np.clip(conf[i], 0.0, 1.0))
                cv2.circle(img, (x, y), 3, (0, int(255 * c), 0), -1)
    
    elif isinstance(detection, BoundingBoxDetection):
        # Draw bbox
        x, y, bw, bh = detection.bbox_xywh
        cv2.rectangle(img, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        label = f"{object_class} {detection.confidence:.2f}"
        cv2.putText(img, label, (x, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Overlay text
    y0 = 30
    def put(line, y):
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    
    ig = ig_metrics.get("ig", 0.0) if ig_metrics else 0.0
    mean_conf = ig_metrics.get("mean_conf", 0.0) if ig_metrics else 0.0
    put(f"Detector: {detector_type} | {object_class}", y0); y0 += 28
    put(f"IG (log-det): {ig:.3f}", y0); y0 += 28
    put(f"Confidence: {mean_conf:.2f}", y0); y0 += 28
    put("SPACE: Capture | Q/ESC: Finish", h - 20)
    
    return img


# ----------------------------------------
# Main
# ----------------------------------------

def main():
    rospy.init_node('object_keypoint_viewpoint_selector', anonymous=True)
    
    camera_topic = rospy.get_param("~camera_topic", "/camera/color/image_raw")
    save_dir = rospy.get_param("~save_dir", "object_keypoint_viewpoints")
    object_class = rospy.get_param("~object_class", "keyboard")
    
    os.makedirs(save_dir, exist_ok=True)
    
    print("=" * 70)
    print("Generic Object Keypoint Viewpoint Selector (TRUE Information Gain)")
    print("=" * 70)
    print(f"Target object: {object_class}")
    print(f"Camera topic: {camera_topic}")
    print(f"Save directory: {save_dir}")
    print("=" * 70)
    print("Instructions:")
    print("  - Press SPACE to capture current image")
    print("  - Press 'q' or ESC to finish and analyze")
    print("=" * 70 + "\n")
    
    try:
        camera = CameraCapture(camera_topic)
        detector = GenericObjectDetector(object_class_name=object_class)
    except Exception as e:
        print(f"❌ Error initializing detector: {e}")
        return
    
    # Determine object type
    has_keypoints = object_class.lower() in KEYPOINT_OBJECTS
    object_type = "keypoint" if has_keypoints else "bbox"
    
    # Initialize IG scorer (will adapt to first detection)
    ig_scorer: Optional[ObjectIGScorer] = None
    
    rospy.loginfo("Waiting for camera images...")
    rospy.sleep(1.0)
    
    captured: List[Tuple[ImageCapture, Dict]] = []
    viewpoint_id = 0
    
    cv2.namedWindow("Object Keypoint Viewpoint Selector", cv2.WINDOW_NORMAL)
    
    try:
        while not rospy.is_shutdown():
            image, _ = camera.get_latest_image()
            if image is None:
                rospy.sleep(0.05)
                continue
            
            detection = detector.detect(image)
            
            ig_metrics = {"ig": 0.0, "mean_conf": 0.0}
            if detection is not None:
                if ig_scorer is None:
                    # Initialize scorer based on detection type
                    if isinstance(detection, KeypointDetection):
                        num_kpts = detection.keypoints_xy.shape[0]
                        ig_scorer = ObjectIGScorer(object_type="keypoint", num_keypoints=num_kpts)
                    else:
                        ig_scorer = ObjectIGScorer(object_type="bbox")
                
                ig_metrics = ig_scorer.score_view(detection)
            
            display = draw_detection_and_info(image, detection, ig_metrics, 
                                            detector.detector_type, object_class)
            cv2.imshow("Object Keypoint Viewpoint Selector", display)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' ') or key == 32:
                if detection is None or ig_scorer is None:
                    print("⚠️  No detection. Not capturing.")
                    continue
                
                viewpoint_id += 1
                timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                
                ig_metrics = ig_scorer.score_view(detection)
                ig_value = ig_metrics["ig"]
                
                filename = os.path.join(save_dir, f"viewpoint_{viewpoint_id:03d}_{timestamp_str}.jpg")
                cv2.imwrite(filename, image)
                
                capture = ImageCapture(
                    image=image.copy(),
                    timestamp=timestamp_str,
                    viewpoint_id=viewpoint_id,
                    score=float(ig_value),
                    metrics={"ig": ig_metrics, "detector": detector.detector_type, "object_class": object_class}
                )
                captured.append((capture, {"ig": ig_metrics, "filename": filename}))
                
                # Update belief after capturing (sequential NBV)
                # This makes subsequent captures evaluated relative to updated (more informed) prior
                ig_scorer.update_belief(detection)
                
                # Log prior uncertainty after update
                prior_logdet = ig_metrics.get("Sigma_post_logdet", 0.0)
                print(f"✅ Captured viewpoint {viewpoint_id} | IG: {ig_value:.3f} | conf: {ig_metrics.get('mean_conf', 0.0):.2f} | {detector.detector_type}")
                print(f"   Updated prior uncertainty (log-det): {prior_logdet:.3f}")
            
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
    print(f"Viewpoint Analysis Results (Object: {object_class}, Type: {object_type})")
    print("=" * 90)
    print(f"{'Rank':<6} {'ID':<6} {'IG':<10} {'Conf':<10} {'Backend':<14} {'File'}")
    print("-" * 90)
    
    for rank, (cap, extra) in enumerate(captured, 1):
        ig = cap.score
        mean_conf = cap.metrics["ig"].get("mean_conf", 0.0)
        backend = cap.metrics["detector"]
        print(f"{rank:<6} {cap.viewpoint_id:<6} {ig:<10.3f} {mean_conf:<10.2f} {backend:<14} {extra['filename']}")
    
    best_cap, best_extra = captured[0]
    print("=" * 90 + "\n")
    print(f"🏆 BEST VIEWPOINT (Object: {object_class}):")
    print(f"   Viewpoint ID: {best_cap.viewpoint_id}")
    print(f"   IG (log-det): {best_cap.score:.3f}")
    print(f"   Backend: {best_cap.metrics['detector']}")
    print(f"   Saved image: {best_extra['filename']}")
    
    # Save annotated best
    best_det = detector.detect(best_cap.image)
    best_metrics = best_cap.metrics["ig"]
    best_annot = draw_detection_and_info(best_cap.image, best_det, best_metrics,
                                        detector.detector_type, object_class)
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
