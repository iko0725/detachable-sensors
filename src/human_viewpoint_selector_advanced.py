#!/usr/bin/env python3
"""
Advanced Human Viewpoint Selector (Research Version)

Uses state-of-the-art methods for human detection and viewpoint evaluation:
- YOLOv8/v9 for human detection (if available)
- MediaPipe for pose estimation
- Information-theoretic metrics (D-optimality inspired)
- Multi-factor quality assessment

Based on recent research:
- VG-AVS: Visually Grounded Active View Selection
- D-Optimality-Based Viewpoint Selection
- ActiveMoCap: Optimized Viewpoint Selection for Human Motion Capture

Usage:
    rosrun detachable_sensors human_viewpoint_selector_advanced.py
    - Press SPACE to capture an image
    - Press 'q' or ESC to finish capturing and analyze
"""

import os
import sys
import rospy
import cv2
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
import threading
from datetime import datetime
from collections import namedtuple
import math

ImageCapture = namedtuple('ImageCapture', ['image', 'timestamp', 'viewpoint_id', 'score', 'metrics'])


class AdvancedHumanDetector:
    """
    Advanced human detection and viewpoint evaluation using modern methods.
    
    Supports:
    - YOLOv8/v9 (if ultralytics available)
    - MediaPipe Pose (if available)
    - HOG fallback
    """
    
    def __init__(self):
        self.detector_type = "HOG"  # Default
        self.yolo_model = None
        self.mediapipe_pose = None
        
        # Try to load YOLOv8/v9 (best option)
        try:
            from ultralytics import YOLO
            # Try YOLOv9 first, fallback to YOLOv8
            try:
                self.yolo_model = YOLO('yolov9t.pt')  # or yolov9c.pt, yolov9e.pt
                self.detector_type = "YOLOv9"
                print("✅ Loaded YOLOv9 for human detection")
            except:
                try:
                    self.yolo_model = YOLO('yolov8n.pt')  # nano version (fastest)
                    self.detector_type = "YOLOv8"
                    print("✅ Loaded YOLOv8 for human detection")
                except:
                    print("⚠️  YOLO not available, using HOG")
        except ImportError:
            print("⚠️  ultralytics not installed. Install with: pip install ultralytics")
            print("   Using HOG detector (less accurate)")
        
        # Try to load MediaPipe for pose estimation
        try:
            import mediapipe as mp
            self.mp_pose = mp.solutions.pose
            self.mediapipe_pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=0.5
            )
            self.mp_drawing = mp.solutions.drawing_utils
            print("✅ Loaded MediaPipe for pose estimation")
        except ImportError:
            print("⚠️  MediaPipe not installed. Install with: pip install mediapipe")
            self.mediapipe_pose = None
        
        # Fallback to HOG if no advanced detectors available
        if self.yolo_model is None:
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            self.detector_type = "HOG"
    
    def detect_humans_yolo(self, image):
        """Detect humans using YOLO (most accurate)"""
        results = self.yolo_model(image, classes=[0], verbose=False)  # class 0 = person
        detections = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0].cpu().numpy())
                w = x2 - x1
                h = y2 - y1
                detections.append((int(x1), int(y1), int(w), int(h), confidence))
        
        return detections
    
    def detect_humans_hog(self, image):
        """Detect humans using HOG (fallback)"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        boxes, weights = self.hog.detectMultiScale(
            gray,
            winStride=(8, 8),
            padding=(32, 32),
            scale=1.05,
            hitThreshold=0.3
        )
        
        detections = []
        for i, (x, y, w, h) in enumerate(boxes):
            confidence = weights[i] if i < len(weights) else 1.0
            detections.append((x, y, w, h, confidence))
        
        return detections
    
    def detect_humans(self, image):
        """Detect humans using best available method"""
        if self.yolo_model is not None:
            return self.detect_humans_yolo(image)
        else:
            return self.detect_humans_hog(image)
    
    def estimate_pose(self, image):
        """
        Estimate human pose using MediaPipe.
        
        Returns:
            List of pose landmarks for each detected person
        """
        if self.mediapipe_pose is None:
            return []
        
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.mediapipe_pose.process(rgb_image)
        
        poses = []
        if results.pose_landmarks:
            # Extract key landmarks
            landmarks = results.pose_landmarks.landmark
            poses.append(landmarks)
        
        return poses
    
    def calculate_information_gain(self, detections, image_shape):
        """
        Calculate information gain using D-optimality inspired approach.
        Higher information = better viewpoint.
        
        Based on: "D-Optimality-Based Viewpoint Selection for Cooperative Manipulation"
        """
        if len(detections) == 0:
            return 0.0
        
        # Information gain factors:
        # 1. Detection confidence (higher = more information)
        confidences = [d[4] for d in detections]
        avg_confidence = np.mean(confidences)
        
        # 2. Coverage (how much of image contains humans)
        total_area = sum([d[2] * d[3] for d in detections])
        image_area = image_shape[0] * image_shape[1]
        coverage = total_area / image_area
        
        # 3. Number of detections (more = more information, but diminishing returns)
        num_detections = len(detections)
        diversity_bonus = min(num_detections, 3) * 0.1  # Max 0.3 for 3+ humans
        
        # 4. Detection quality (larger detections = closer = more information)
        sizes = [d[2] * d[3] for d in detections]
        avg_size = np.mean(sizes)
        size_score = min(avg_size / 50000.0, 1.0)  # Normalize
        
        # Combined information gain
        info_gain = (avg_confidence * 0.4 + 
                    coverage * 0.3 + 
                    size_score * 0.2 + 
                    diversity_bonus)
        
        return info_gain
    
    def calculate_pose_visibility(self, poses):
        """
        Calculate pose visibility score.
        More visible keypoints = better viewpoint for monitoring.
        
        Based on: "ActiveMoCap: Optimized Viewpoint Selection for Active Human Motion Capture"
        """
        if len(poses) == 0:
            return 0.0
        
        # Key landmarks for monitoring (face, torso, limbs)
        important_landmarks = [
            0,   # nose
            2, 5,  # left/right eye
            7, 8,  # left/right ear
            11, 12,  # left/right shoulder
            13, 14,  # left/right elbow
            15, 16,  # left/right wrist
            23, 24,  # left/right hip
            25, 26,  # left/right knee
            27, 28,  # left/right ankle
        ]
        
        visibility_scores = []
        for pose in poses:
            visible_count = 0
            for idx in important_landmarks:
                if idx < len(pose):
                    # Check if landmark is visible (z > 0 means visible)
                    if pose[idx].visibility > 0.5:  # MediaPipe visibility threshold
                        visible_count += 1
            
            visibility_ratio = visible_count / len(important_landmarks)
            visibility_scores.append(visibility_ratio)
        
        return np.mean(visibility_scores) if visibility_scores else 0.0
    
    def calculate_image_quality(self, image):
        """Calculate advanced image quality metrics"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 1. Sharpness (Laplacian variance)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # 2. Brightness (mean intensity)
        brightness = np.mean(gray)
        
        # 3. Contrast (standard deviation)
        contrast = np.std(gray)
        
        # 4. Dynamic range
        dynamic_range = np.max(gray) - np.min(gray)
        
        # 5. Noise estimation (using variance of Laplacian in small regions)
        h, w = gray.shape
        noise_estimate = np.std(cv2.GaussianBlur(gray, (5, 5), 0) - gray)
        
        # 6. Exposure quality (how well-exposed the image is)
        # Good exposure: mean around 128, not too dark or bright
        exposure_quality = 1.0 - abs(brightness - 128) / 128.0
        
        return {
            'sharpness': laplacian_var,
            'brightness': brightness,
            'contrast': contrast,
            'dynamic_range': dynamic_range,
            'noise': noise_estimate,
            'exposure_quality': exposure_quality
        }
    
    def evaluate_viewpoint(self, image):
        """
        Advanced viewpoint evaluation using multiple criteria.
        
        Based on recent research:
        - Information-theoretic metrics (D-optimality)
        - Pose visibility (ActiveMoCap)
        - Multi-factor quality assessment
        """
        # Detect humans
        detections = self.detect_humans(image)
        
        # Estimate pose
        poses = self.estimate_pose(image)
        
        # Calculate metrics
        num_humans = len(detections)
        max_confidence = max([d[4] for d in detections]) if detections else 0.0
        avg_confidence = np.mean([d[4] for d in detections]) if detections else 0.0
        
        # Information gain (D-optimality inspired)
        info_gain = self.calculate_information_gain(detections, image.shape)
        
        # Pose visibility
        pose_visibility = self.calculate_pose_visibility(poses)
        
        # Image quality
        quality = self.calculate_image_quality(image)
        
        # Human coverage
        human_coverage = 0.0
        if detections:
            total_human_area = sum([d[2] * d[3] for d in detections])
            image_area = image.shape[0] * image.shape[1]
            human_coverage = total_human_area / image_area
        
        # Average human size
        avg_human_size = 0.0
        if detections:
            sizes = [d[2] * d[3] for d in detections]
            avg_human_size = np.mean(sizes)
        
        # Calculate composite score (0-100)
        score = 0.0
        
        # Information gain factor (40% weight)
        score += 40.0 * info_gain
        
        # Pose visibility factor (20% weight) - important for monitoring
        score += 20.0 * pose_visibility
        
        # Image quality factors (30% weight)
        # Sharpness (normalized, good >100)
        sharpness_score = min(quality['sharpness'] / 100.0, 1.0) * 10.0
        score += sharpness_score
        
        # Contrast (normalized, good >30)
        contrast_score = min(quality['contrast'] / 30.0, 1.0) * 8.0
        score += contrast_score
        
        # Exposure quality
        score += 12.0 * quality['exposure_quality']
        
        # Human size factor (10% weight)
        if avg_human_size > 0:
            size_score = min(avg_human_size / 50000.0, 1.0) * 10.0
            score += size_score
        
        return {
            'num_humans': num_humans,
            'max_confidence': max_confidence,
            'avg_confidence': avg_confidence,
            'human_coverage': human_coverage,
            'avg_human_size': avg_human_size,
            'info_gain': info_gain,
            'pose_visibility': pose_visibility,
            'quality': quality,
            'score': score,
            'detections': detections,
            'poses': poses,
            'detector_type': self.detector_type
        }


class CameraCapture:
    """Captures images from ROS camera topic"""
    
    def __init__(self, topic_name="/camera/color/image_raw"):
        self.topic_name = topic_name
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.latest_image = None
        self.latest_timestamp = None
        
        self.subscriber = rospy.Subscriber(
            topic_name,
            Image,
            self.image_callback,
            queue_size=1
        )
        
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


def draw_detections_advanced(image, detections, evaluation, detector_type):
    """Draw detections and evaluation info with pose landmarks if available"""
    img = image.copy()
    
    # Draw bounding boxes
    for x, y, w, h, confidence in detections:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        label = f"Human {confidence:.2f}"
        cv2.putText(img, label, (x, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Draw pose landmarks if available
    if evaluation.get('poses') and len(evaluation['poses']) > 0:
        try:
            import mediapipe as mp
            mp_drawing = mp.solutions.drawing_utils
            mp_pose = mp.solutions.pose
            
            # Convert to RGB for MediaPipe
            rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Create pose results object (simplified)
            # Note: This is a simplified version - full implementation would use MediaPipe's drawing utils
            for pose_landmarks in evaluation['poses']:
                # Draw key points (simplified)
                for landmark in pose_landmarks:
                    if landmark.visibility > 0.5:
                        x_pixel = int(landmark.x * img.shape[1])
                        y_pixel = int(landmark.y * img.shape[0])
                        cv2.circle(img, (x_pixel, y_pixel), 3, (255, 0, 0), -1)
        except:
            pass  # Skip pose drawing if MediaPipe not available
    
    # Draw evaluation info
    info_y = 30
    cv2.putText(img, f"Score: {evaluation['score']:.1f} | {detector_type}", (10, info_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    info_y += 30
    cv2.putText(img, f"Humans: {evaluation['num_humans']}", (10, info_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    info_y += 25
    cv2.putText(img, f"Info Gain: {evaluation['info_gain']:.2f}", (10, info_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    info_y += 25
    cv2.putText(img, f"Pose Visibility: {evaluation['pose_visibility']:.2f}", (10, info_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    info_y += 25
    cv2.putText(img, f"Sharpness: {evaluation['quality']['sharpness']:.1f}", (10, info_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return img


def main():
    rospy.init_node('human_viewpoint_selector_advanced', anonymous=True)
    
    camera_topic = rospy.get_param("~camera_topic", "/camera/color/image_raw")
    save_dir = rospy.get_param("~save_dir", "human_viewpoints_advanced")
    
    os.makedirs(save_dir, exist_ok=True)
    
    print("="*70)
    print("Advanced Human Viewpoint Selector (Research Version)")
    print("="*70)
    print("Features:")
    print("  - YOLOv8/v9 human detection (if available)")
    print("  - MediaPipe pose estimation (if available)")
    print("  - Information-theoretic metrics (D-optimality inspired)")
    print("  - Pose visibility assessment (ActiveMoCap inspired)")
    print("="*70)
    print(f"Camera topic: {camera_topic}")
    print(f"Save directory: {save_dir}")
    print("\nInstructions:")
    print("  - Press SPACE to capture current image")
    print("  - Press 'q' or ESC to finish and analyze")
    print("="*70 + "\n")
    
    camera = CameraCapture(camera_topic)
    detector = AdvancedHumanDetector()
    
    print("Waiting for camera images...")
    rospy.sleep(1.0)
    
    captured_images = []
    viewpoint_id = 0
    
    cv2.namedWindow("Advanced Human Viewpoint Selector", cv2.WINDOW_NORMAL)
    
    print("Ready! Press SPACE to capture, 'q' to finish.\n")
    
    try:
        while not rospy.is_shutdown():
            image, timestamp = camera.get_latest_image()
            
            if image is None:
                rospy.sleep(0.1)
                continue
            
            # Real-time evaluation
            current_detections = detector.detect_humans(image)
            current_eval = detector.evaluate_viewpoint(image)
            display_image = draw_detections_advanced(
                image, current_detections, current_eval, current_eval['detector_type'])
            
            # Instructions
            cv2.putText(display_image, "SPACE: Capture | Q: Finish", 
                       (10, display_image.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(display_image, f"Captured: {len(captured_images)}", 
                       (10, display_image.shape[0] - 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            cv2.imshow("Advanced Human Viewpoint Selector", display_image)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' ') or key == 32:
                viewpoint_id += 1
                timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                
                evaluation = detector.evaluate_viewpoint(image)
                
                filename = os.path.join(save_dir, f"viewpoint_{viewpoint_id:03d}_{timestamp_str}.jpg")
                cv2.imwrite(filename, image)
                
                capture = ImageCapture(
                    image=image.copy(),
                    timestamp=timestamp_str,
                    viewpoint_id=viewpoint_id,
                    score=evaluation['score'],
                    metrics=evaluation
                )
                captured_images.append((capture, evaluation))
                
                print(f"✅ Captured viewpoint {viewpoint_id} (Score: {evaluation['score']:.2f})")
                print(f"   - Detector: {evaluation['detector_type']}")
                print(f"   - Humans: {evaluation['num_humans']}")
                print(f"   - Info Gain: {evaluation['info_gain']:.2f}")
                print(f"   - Pose Visibility: {evaluation['pose_visibility']:.2f}")
                print(f"   - Sharpness: {evaluation['quality']['sharpness']:.1f}\n")
                
            elif key == ord('q') or key == 27:
                print("\n" + "="*70)
                print("Finished capturing. Analyzing viewpoints...")
                print("="*70 + "\n")
                break
            
            rospy.sleep(0.05)
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        cv2.destroyAllWindows()
    
    if len(captured_images) == 0:
        print("❌ No images captured. Exiting.")
        return
    
    print(f"Analyzing {len(captured_images)} captured viewpoints...\n")
    
    # Sort by score
    captured_images.sort(key=lambda x: x[1]['score'], reverse=True)
    
    # Display results
    print("="*90)
    print("Viewpoint Analysis Results (Advanced Metrics)")
    print("="*90)
    print(f"{'Rank':<6} {'ID':<6} {'Score':<8} {'InfoGain':<10} {'PoseVis':<10} {'Humans':<8} {'Conf':<8} {'Sharp':<8}")
    print("-"*90)
    
    for rank, (capture, evaluation) in enumerate(captured_images, 1):
        print(f"{rank:<6} {capture.viewpoint_id:<6} {evaluation['score']:<8.2f} "
              f"{evaluation['info_gain']:<10.2f} {evaluation['pose_visibility']:<10.2f} "
              f"{evaluation['num_humans']:<8} {evaluation['max_confidence']:<8.2f} "
              f"{evaluation['quality']['sharpness']:<8.1f}")
    
    print("="*90 + "\n")
    
    # Best viewpoint
    best_capture, best_eval = captured_images[0]
    
    print("🏆 BEST VIEWPOINT (Research Metrics):")
    print(f"   Viewpoint ID: {best_capture.viewpoint_id}")
    print(f"   Overall Score: {best_eval['score']:.2f}")
    print(f"   Detector: {best_eval['detector_type']}")
    print(f"   Information Gain: {best_eval['info_gain']:.2f} (D-optimality inspired)")
    print(f"   Pose Visibility: {best_eval['pose_visibility']:.2f} (ActiveMoCap inspired)")
    print(f"   Humans detected: {best_eval['num_humans']}")
    print(f"   Max confidence: {best_eval['max_confidence']:.2f}")
    print(f"   Human coverage: {best_eval['human_coverage']*100:.1f}%")
    print(f"   Image quality:")
    print(f"     - Sharpness: {best_eval['quality']['sharpness']:.1f}")
    print(f"     - Exposure: {best_eval['quality']['exposure_quality']:.2f}")
    print(f"     - Contrast: {best_eval['quality']['contrast']:.1f}")
    
    # Save best image
    best_filename = os.path.join(save_dir, f"BEST_viewpoint_{best_capture.viewpoint_id}.jpg")
    best_image_annotated = draw_detections_advanced(
        best_capture.image, best_eval['detections'], best_eval, best_eval['detector_type'])
    cv2.imwrite(best_filename, best_image_annotated)
    print(f"\n   ✅ Best image saved: {best_filename}")
    
    # Display best image
    print("\nDisplaying best viewpoint (press any key to close)...")
    cv2.namedWindow("Best Viewpoint", cv2.WINDOW_NORMAL)
    cv2.imshow("Best Viewpoint", best_image_annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    print("\n✅ Analysis complete!")
    print("\n📚 Research References:")
    print("  - D-Optimality-Based Viewpoint Selection (2024)")
    print("  - ActiveMoCap: Optimized Viewpoint Selection (2019)")
    print("  - VG-AVS: Visually Grounded Active View Selection (2024)")


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
