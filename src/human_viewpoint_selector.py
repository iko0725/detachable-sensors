#!/usr/bin/env python3
"""
Human Viewpoint Selector

Captures RGB images from camera on key press and evaluates which viewpoint
provides the best view of a human for monitoring purposes.

Usage:
    rosrun detachable_sensors human_viewpoint_selector.py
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

# Human detection using OpenCV's HOG descriptor
try:
    # Try to use YOLO if available (better detection)
    import torch
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

ImageCapture = namedtuple('ImageCapture', ['image', 'timestamp', 'viewpoint_id', 'score'])


class HumanDetector:
    """Detects humans in images and evaluates image quality"""
    
    def __init__(self):
        # Initialize HOG descriptor for human detection
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        
        # Detection parameters
        self.hit_threshold = 0.3  # Lower = more detections, higher = fewer but more confident
        self.win_stride = (8, 8)
        self.padding = (32, 32)
        self.scale = 1.05
        
    def detect_humans(self, image):
        """
        Detect humans in image using HOG detector.
        
        Returns:
            List of detections: [(x, y, w, h, confidence), ...]
        """
        # Convert to grayscale for HOG
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect humans
        boxes, weights = self.hog.detectMultiScale(
            gray,
            winStride=self.win_stride,
            padding=self.padding,
            scale=self.scale,
            hitThreshold=self.hit_threshold
        )
        
        detections = []
        for i, (x, y, w, h) in enumerate(boxes):
            confidence = weights[i] if i < len(weights) else 1.0
            detections.append((x, y, w, h, confidence))
        
        return detections
    
    def calculate_image_quality(self, image):
        """
        Calculate image quality metrics.
        
        Returns:
            Dictionary with quality metrics
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 1. Sharpness (Laplacian variance)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # 2. Brightness (mean intensity)
        brightness = np.mean(gray)
        
        # 3. Contrast (standard deviation)
        contrast = np.std(gray)
        
        # 4. Dynamic range
        dynamic_range = np.max(gray) - np.min(gray)
        
        return {
            'sharpness': laplacian_var,
            'brightness': brightness,
            'contrast': contrast,
            'dynamic_range': dynamic_range
        }
    
    def evaluate_viewpoint(self, image):
        """
        Evaluate how good this viewpoint is for human monitoring.
        
        Returns:
            Dictionary with evaluation metrics and overall score
        """
        # Detect humans
        detections = self.detect_humans(image)
        
        # Calculate image quality
        quality = self.calculate_image_quality(image)
        
        # Calculate evaluation metrics
        num_humans = len(detections)
        max_confidence = max([d[4] for d in detections]) if detections else 0.0
        avg_confidence = np.mean([d[4] for d in detections]) if detections else 0.0
        
        # Calculate human coverage (how much of image contains humans)
        human_coverage = 0.0
        if detections:
            total_human_area = sum([d[2] * d[3] for d in detections])  # w * h
            image_area = image.shape[0] * image.shape[1]
            human_coverage = total_human_area / image_area
        
        # Calculate average human size (larger = closer/better view)
        avg_human_size = 0.0
        if detections:
            sizes = [d[2] * d[3] for d in detections]  # w * h
            avg_human_size = np.mean(sizes)
        
        # Calculate score (weighted combination of factors)
        # Higher score = better viewpoint
        score = 0.0
        
        # Human detection factors (60% weight)
        if num_humans > 0:
            score += 30.0 * min(num_humans, 2) / 2.0  # Prefer 1-2 humans, max 30 points
            score += 20.0 * max_confidence  # Detection confidence, max 20 points
            score += 10.0 * min(human_coverage, 0.5) * 2  # Coverage, max 10 points
        
        # Image quality factors (30% weight)
        # Normalize sharpness (typical range: 0-1000, good: >100)
        sharpness_score = min(quality['sharpness'] / 100.0, 1.0) * 15.0
        score += sharpness_score
        
        # Normalize contrast (typical range: 0-128, good: >30)
        contrast_score = min(quality['contrast'] / 30.0, 1.0) * 10.0
        score += contrast_score
        
        # Brightness (prefer middle range: 80-180)
        if 80 <= quality['brightness'] <= 180:
            brightness_score = 5.0
        else:
            brightness_score = max(0, 5.0 - abs(quality['brightness'] - 130) / 50.0)
        score += brightness_score
        
        # Human size factor (10% weight) - prefer larger humans (closer view)
        if avg_human_size > 0:
            # Normalize: typical human in image is 5000-50000 pixels
            size_score = min(avg_human_size / 50000.0, 1.0) * 10.0
            score += size_score
        
        return {
            'num_humans': num_humans,
            'max_confidence': max_confidence,
            'avg_confidence': avg_confidence,
            'human_coverage': human_coverage,
            'avg_human_size': avg_human_size,
            'quality': quality,
            'score': score,
            'detections': detections
        }


class CameraCapture:
    """Captures images from ROS camera topic"""
    
    def __init__(self, topic_name="/camera/color/image_raw"):
        self.topic_name = topic_name
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.latest_image = None
        self.latest_timestamp = None
        
        # Subscribe to camera topic
        self.subscriber = rospy.Subscriber(
            topic_name,
            Image,
            self.image_callback,
            queue_size=1
        )
        
        rospy.loginfo(f"Subscribed to camera topic: {topic_name}")
    
    def image_callback(self, msg):
        """Callback for receiving camera images"""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            with self.lock:
                self.latest_image = cv_image
                self.latest_timestamp = rospy.Time.now()
        except Exception as e:
            rospy.logwarn(f"Error converting image: {e}")
    
    def get_latest_image(self):
        """Get the latest captured image"""
        with self.lock:
            if self.latest_image is not None:
                return self.latest_image.copy(), self.latest_timestamp
            return None, None


def draw_detections(image, detections, evaluation):
    """Draw human detections and evaluation info on image"""
    img = image.copy()
    
    # Draw bounding boxes
    for x, y, w, h, confidence in detections:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        label = f"Human {confidence:.2f}"
        cv2.putText(img, label, (x, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Draw evaluation info
    info_y = 30
    cv2.putText(img, f"Score: {evaluation['score']:.1f}", (10, info_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    info_y += 30
    cv2.putText(img, f"Humans: {evaluation['num_humans']}", (10, info_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    info_y += 25
    cv2.putText(img, f"Confidence: {evaluation['max_confidence']:.2f}", (10, info_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    info_y += 25
    cv2.putText(img, f"Sharpness: {evaluation['quality']['sharpness']:.1f}", (10, info_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return img


def main():
    rospy.init_node('human_viewpoint_selector', anonymous=True)
    
    # Get parameters
    camera_topic = rospy.get_param("~camera_topic", "/camera/color/image_raw")
    save_dir = rospy.get_param("~save_dir", "human_viewpoints")
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    print("="*60)
    print("Human Viewpoint Selector")
    print("="*60)
    print(f"Camera topic: {camera_topic}")
    print(f"Save directory: {save_dir}")
    print("\nInstructions:")
    print("  - Press SPACE to capture current image")
    print("  - Press 'q' or ESC to finish and analyze")
    print("  - Images will be saved and best viewpoint will be selected")
    print("="*60 + "\n")
    
    # Initialize components
    camera = CameraCapture(camera_topic)
    detector = HumanDetector()
    
    # Wait for first image
    print("Waiting for camera images...")
    rospy.sleep(1.0)
    
    captured_images = []
    viewpoint_id = 0
    
    # Create display window
    cv2.namedWindow("Human Viewpoint Selector", cv2.WINDOW_NORMAL)
    
    print("Ready! Press SPACE to capture, 'q' to finish.\n")
    
    try:
        while not rospy.is_shutdown():
            # Get latest image
            image, timestamp = camera.get_latest_image()
            
            if image is None:
                rospy.sleep(0.1)
                continue
            
            # Show current view with detection overlay
            current_detections = detector.detect_humans(image)
            current_eval = detector.evaluate_viewpoint(image)
            display_image = draw_detections(image, current_detections, current_eval)
            
            # Add instruction text
            cv2.putText(display_image, "SPACE: Capture | Q: Finish", 
                       (10, display_image.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(display_image, f"Captured: {len(captured_images)}", 
                       (10, display_image.shape[0] - 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            cv2.imshow("Human Viewpoint Selector", display_image)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' ') or key == 32:  # SPACE
                # Capture image
                viewpoint_id += 1
                timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                
                # Evaluate this viewpoint
                evaluation = detector.evaluate_viewpoint(image)
                
                # Save image
                filename = os.path.join(save_dir, f"viewpoint_{viewpoint_id:03d}_{timestamp_str}.jpg")
                cv2.imwrite(filename, image)
                
                # Store capture info
                capture = ImageCapture(
                    image=image.copy(),
                    timestamp=timestamp_str,
                    viewpoint_id=viewpoint_id,
                    score=evaluation['score']
                )
                captured_images.append((capture, evaluation))
                
                print(f"✅ Captured viewpoint {viewpoint_id} (Score: {evaluation['score']:.2f})")
                print(f"   - Humans detected: {evaluation['num_humans']}")
                print(f"   - Max confidence: {evaluation['max_confidence']:.2f}")
                print(f"   - Sharpness: {evaluation['quality']['sharpness']:.1f}")
                print(f"   - Saved: {filename}\n")
                
            elif key == ord('q') or key == 27:  # 'q' or ESC
                print("\n" + "="*60)
                print("Finished capturing. Analyzing viewpoints...")
                print("="*60 + "\n")
                break
            
            rospy.sleep(0.05)
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        cv2.destroyAllWindows()
    
    # Analyze all captured images
    if len(captured_images) == 0:
        print("❌ No images captured. Exiting.")
        return
    
    print(f"Analyzing {len(captured_images)} captured viewpoints...\n")
    
    # Sort by score (highest first)
    captured_images.sort(key=lambda x: x[1]['score'], reverse=True)
    
    # Display results
    print("="*60)
    print("Viewpoint Analysis Results")
    print("="*60)
    print(f"{'Rank':<6} {'ID':<6} {'Score':<8} {'Humans':<8} {'Confidence':<12} {'Sharpness':<10}")
    print("-"*60)
    
    for rank, (capture, evaluation) in enumerate(captured_images, 1):
        print(f"{rank:<6} {capture.viewpoint_id:<6} {evaluation['score']:<8.2f} "
              f"{evaluation['num_humans']:<8} {evaluation['max_confidence']:<12.2f} "
              f"{evaluation['quality']['sharpness']:<10.1f}")
    
    print("="*60 + "\n")
    
    # Best viewpoint
    best_capture, best_eval = captured_images[0]
    
    print("🏆 BEST VIEWPOINT:")
    print(f"   Viewpoint ID: {best_capture.viewpoint_id}")
    print(f"   Score: {best_eval['score']:.2f}")
    print(f"   Humans detected: {best_eval['num_humans']}")
    print(f"   Max confidence: {best_eval['max_confidence']:.2f}")
    print(f"   Human coverage: {best_eval['human_coverage']*100:.1f}%")
    print(f"   Average human size: {best_eval['avg_human_size']:.0f} pixels")
    print(f"   Image quality:")
    print(f"     - Sharpness: {best_eval['quality']['sharpness']:.1f}")
    print(f"     - Brightness: {best_eval['quality']['brightness']:.1f}")
    print(f"     - Contrast: {best_eval['quality']['contrast']:.1f}")
    
    # Save best image with annotations
    best_filename = os.path.join(save_dir, f"BEST_viewpoint_{best_capture.viewpoint_id}.jpg")
    best_image_annotated = draw_detections(best_capture.image, best_eval['detections'], best_eval)
    cv2.imwrite(best_filename, best_image_annotated)
    print(f"\n   ✅ Best image saved: {best_filename}")
    
    # Display best image
    print("\nDisplaying best viewpoint (press any key to close)...")
    cv2.namedWindow("Best Viewpoint", cv2.WINDOW_NORMAL)
    cv2.imshow("Best Viewpoint", best_image_annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    print("\n✅ Analysis complete!")


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
