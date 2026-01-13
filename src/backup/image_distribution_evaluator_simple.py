#!/usr/bin/env python3
"""
Image Distribution Evaluator

Evaluates whether a single image is "in distribution" compared to a dataset of images.
Uses feature extraction (CLIP or CNN) and statistical methods to quantify distribution similarity.

Author: Auto-generated
"""

import os
import cv2
import numpy as np
import rospy
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass
import json
import threading
from cv_bridge import CvBridge
from sensor_msgs.msg import Image


@dataclass
class DistributionStats:
    """Statistics about the dataset distribution."""
    mean: np.ndarray  # Mean feature vector
    cov: np.ndarray   # Covariance matrix
    features: np.ndarray  # All feature vectors (N x D)
    n_samples: int
    feature_dim: int


@dataclass
class InDistributionScore:
    """Result of in-distribution evaluation."""
    is_in_distribution: bool  # Binary decision
    confidence: float  # 0-1 score (1 = fully in distribution)
    metrics: Dict[str, float]  # Individual metric scores
    percentile_rank: float  # Percentile rank in dataset (0-100)
    method: str  # Method used for evaluation


class ImageDistributionEvaluator:
    """
    Evaluates whether a single image is in distribution compared to a dataset.
    
    Methods:
    1. Feature-based similarity (CLIP or CNN)
    2. Statistical distance (Mahalanobis, cosine similarity)
    3. Nearest neighbor distance
    4. Percentile ranking
    """
    
    def __init__(self, 
                 feature_extractor: str = "clip",
                 threshold_percentile: float = 5.0,
                 use_mahalanobis: bool = True):
        """
        Args:
            feature_extractor: "clip" or "resnet" or "efficientnet"
            threshold_percentile: Percentile threshold for OOD detection (default: 5th percentile)
            use_mahalanobis: Whether to use Mahalanobis distance (requires sufficient samples)
        """
        self.feature_extractor_type = feature_extractor.lower()
        self.threshold_percentile = threshold_percentile
        self.use_mahalanobis = use_mahalanobis
        self.model = None
        self.processor = None
        self.distribution_stats: Optional[DistributionStats] = None
        
        # Initialize feature extractor
        self._init_feature_extractor()
    
    def _init_feature_extractor(self):
        """Initialize the feature extractor model."""
        if self.feature_extractor_type == "clip":
            try:
                import torch
                from transformers import CLIPProcessor, CLIPModel
                self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
                self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                self.model.eval()
                print("✅ Loaded CLIP feature extractor")
            except ImportError:
                raise ImportError("CLIP requires: pip install transformers torch")
        elif self.feature_extractor_type == "resnet":
            try:
                import torch
                import torchvision.models as models
                import torchvision.transforms as transforms
                self.model = models.resnet50(pretrained=True)
                self.model.fc = torch.nn.Identity()  # Remove classification head
                self.model.eval()
                self.transform = transforms.Compose([
                    transforms.ToPILImage(),
                    transforms.Resize(256),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                       std=[0.229, 0.224, 0.225])
                ])
                print("✅ Loaded ResNet50 feature extractor")
            except ImportError:
                raise ImportError("ResNet requires: pip install torch torchvision")
        else:
            raise ValueError(f"Unknown feature extractor: {self.feature_extractor_type}")
    
    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract feature vector from image.
        
        Args:
            image: BGR image (OpenCV format)
        
        Returns:
            Feature vector (1D numpy array)
        """
        if self.feature_extractor_type == "clip":
            return self._extract_clip_features(image)
        elif self.feature_extractor_type == "resnet":
            return self._extract_resnet_features(image)
    
    def _extract_clip_features(self, image: np.ndarray) -> np.ndarray:
        """Extract features using CLIP."""
        import torch
        from PIL import Image
        
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)
        
        # Process
        inputs = self.processor(images=pil_image, return_tensors="pt", padding=True)
        
        with torch.no_grad():
            outputs = self.model.get_image_features(**inputs)
            features = outputs[0].cpu().numpy()
        
        # Normalize
        features = features / (np.linalg.norm(features) + 1e-9)
        return features
    
    def _extract_resnet_features(self, image: np.ndarray) -> np.ndarray:
        """Extract features using ResNet."""
        import torch
        
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Transform
        tensor = self.transform(rgb_image).unsqueeze(0)
        
        with torch.no_grad():
            features = self.model(tensor)
            features = features[0].cpu().numpy()
        
        # Normalize
        features = features / (np.linalg.norm(features) + 1e-9)
        return features
    
    def fit_dataset(self, dataset_images: List[np.ndarray], verbose: bool = True):
        """
        Fit the evaluator to a dataset of images.
        Computes distribution statistics (mean, covariance, etc.)
        
        Args:
            dataset_images: List of images (BGR format)
            verbose: Whether to print progress
        """
        if verbose:
            print(f"📊 Fitting to {len(dataset_images)} images...")
        
        # Extract features from all images
        features_list = []
        for i, img in enumerate(dataset_images):
            if verbose and (i + 1) % 10 == 0:
                print(f"   Processing {i+1}/{len(dataset_images)}...")
            
            try:
                feat = self.extract_features(img)
                features_list.append(feat)
            except Exception as e:
                rospy.logwarn(f"Failed to extract features from image {i}: {e}")
                continue
        
        if len(features_list) == 0:
            raise ValueError("No valid features extracted from dataset")
        
        features = np.array(features_list)  # Shape: (N, D)
        
        # Compute statistics
        mean = np.mean(features, axis=0)
        
        # Compute covariance (for Mahalanobis distance)
        if len(features) > 1:
            # Center features
            centered = features - mean
            cov = np.cov(centered.T)
            
            # Add small regularization for numerical stability
            cov += np.eye(cov.shape[0]) * 1e-6
        else:
            # Single sample: use identity
            cov = np.eye(features.shape[1])
        
        self.distribution_stats = DistributionStats(
            mean=mean,
            cov=cov,
            features=features,
            n_samples=len(features),
            feature_dim=features.shape[1]
        )
        
        if verbose:
            print(f"✅ Fitted to {len(features)} samples (feature dim: {features.shape[1]})")
    
    def evaluate(self, image: np.ndarray, return_metrics: bool = True) -> InDistributionScore:
        """
        Evaluate whether image is in distribution.
        
        Args:
            image: Single image to evaluate (BGR format)
            return_metrics: Whether to return detailed metrics
        
        Returns:
            InDistributionScore with confidence and metrics
        """
        if self.distribution_stats is None:
            raise ValueError("Must call fit_dataset() first")
        
        # Extract features
        query_features = self.extract_features(image)
        
        # Compute various distance metrics
        metrics = {}
        
        # 1. Cosine similarity to mean
        cosine_sim = np.dot(query_features, self.distribution_stats.mean)
        metrics['cosine_similarity'] = float(cosine_sim)
        
        # 2. Euclidean distance to mean
        euclidean_dist = np.linalg.norm(query_features - self.distribution_stats.mean)
        metrics['euclidean_distance'] = float(euclidean_dist)
        
        # 3. Nearest neighbor distance (in feature space)
        distances_to_dataset = np.linalg.norm(
            self.distribution_stats.features - query_features, 
            axis=1
        )
        nn_distance = np.min(distances_to_dataset)
        metrics['nearest_neighbor_distance'] = float(nn_distance)
        
        # 4. Percentile rank (what percentage of dataset images are farther from mean than query)
        # Interpretation: Higher percentile = query is closer to mean (more in-distribution)
        # Calculation: percentage of dataset images with distance >= query_distance
        # Example: If query_distance=0.1 and 90% of dataset has distance >= 0.1,
        #          then percentile_rank = 90% (query is closer to mean than 90% of dataset)
        dataset_distances_to_mean = np.linalg.norm(
            self.distribution_stats.features - self.distribution_stats.mean,
            axis=1
        )
        query_distance_to_mean = euclidean_dist
        
        # Calculate percentile rank: percentage of dataset images with distance >= query_distance
        # This means: query is closer to mean than X% of dataset images
        percentile_rank = (dataset_distances_to_mean >= query_distance_to_mean).mean() * 100.0
        
        metrics['percentile_rank'] = float(percentile_rank)
        
        # 5. Mahalanobis distance (if enabled and sufficient samples)
        mahalanobis_dist = None
        if self.use_mahalanobis and self.distribution_stats.n_samples > self.distribution_stats.feature_dim:
            try:
                inv_cov = np.linalg.inv(self.distribution_stats.cov)
                diff = query_features - self.distribution_stats.mean
                mahalanobis_dist = np.sqrt(diff @ inv_cov @ diff)
                metrics['mahalanobis_distance'] = float(mahalanobis_dist)
            except np.linalg.LinAlgError:
                rospy.logwarn("Covariance matrix is singular, skipping Mahalanobis distance")
        
        # Combine metrics into confidence score
        # Higher cosine similarity = more in distribution
        # Lower distances = more in distribution
        # Higher percentile rank = more in distribution
        
        # Normalize metrics to [0, 1] range
        # Cosine similarity is already [-1, 1], map to [0, 1]
        cosine_score = (cosine_sim + 1.0) / 2.0
        
        # Euclidean distance: normalize by max distance in dataset
        max_euclidean = np.max(dataset_distances_to_mean)
        euclidean_score = 1.0 - min(euclidean_dist / (max_euclidean + 1e-9), 1.0)
        
        # NN distance: normalize by max NN distance
        max_nn_dist = np.max(distances_to_dataset)
        nn_score = 1.0 - min(nn_distance / (max_nn_dist + 1e-9), 1.0)
        
        # Percentile rank: already in [0, 100], normalize to [0, 1]
        percentile_score = percentile_rank / 100.0
        
        # Weighted combination (can be tuned)
        weights = {
            'cosine': 0.3,
            'euclidean': 0.2,
            'nn': 0.2,
            'percentile': 0.3
        }
        
        confidence = (
            weights['cosine'] * cosine_score +
            weights['euclidean'] * euclidean_score +
            weights['nn'] * nn_score +
            weights['percentile'] * percentile_score
        )
        
        # Add Mahalanobis if available
        if mahalanobis_dist is not None:
            # Normalize Mahalanobis distance (typically follows chi-squared distribution)
            # Use percentile-based normalization
            mahal_scores = []
            for feat in self.distribution_stats.features:
                diff = feat - self.distribution_stats.mean
                try:
                    mahal = np.sqrt(diff @ inv_cov @ diff)
                    mahal_scores.append(mahal)
                except:
                    pass
            
            if len(mahal_scores) > 0:
                max_mahal = np.max(mahal_scores)
                mahal_score = 1.0 - min(mahalanobis_dist / (max_mahal + 1e-9), 1.0)
                confidence = 0.7 * confidence + 0.3 * mahal_score
                metrics['mahalanobis_score'] = float(mahal_score)
        
        # Binary decision: in distribution if above threshold percentile
        is_in_distribution = percentile_rank >= self.threshold_percentile
        
        return InDistributionScore(
            is_in_distribution=is_in_distribution,
            confidence=float(confidence),
            metrics=metrics,
            percentile_rank=float(percentile_rank),
            method=self.feature_extractor_type
        )


def load_images_from_directory(directory: Union[str, Path]) -> List[np.ndarray]:
    """
    Load all images from a directory.
    
    Args:
        directory: Path to directory containing images
    
    Returns:
        List of images (BGR format)
    """
    directory = Path(directory)
    if not directory.exists():
        raise ValueError(f"Directory does not exist: {directory}")
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_paths = [
        p for p in directory.iterdir() 
        if p.suffix.lower() in image_extensions
    ]
    
    images = []
    for img_path in sorted(image_paths):
        img = cv2.imread(str(img_path))
        if img is not None:
            images.append(img)
        else:
            rospy.logwarn(f"Failed to load image: {img_path}")
    
    return images


class CameraCapture:
    """ROS camera subscriber for real-time image capture."""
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


def visualize_id_confidence(image: np.ndarray, result: InDistributionScore) -> np.ndarray:
    """
    Visualize in-distribution confidence on image.
    Similar style to viewpoint selector visualization.
    
    Args:
        image: Input image (BGR)
        result: InDistributionScore result
    
    Returns:
        Annotated image
    """
    img = image.copy()
    h, w = img.shape[:2]
    
    # Color based on confidence
    # Green = in distribution (high confidence)
    # Red = out of distribution (low confidence)
    if result.is_in_distribution:
        color = (0, 255, 0)  # Green
        status = "IN DISTRIBUTION"
    else:
        color = (0, 0, 255)  # Red
        status = "OUT OF DISTRIBUTION"
    
    # Draw semi-transparent overlay
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.3, img, 0.7, 0, img)
    
    # Overlay text
    y0 = 30
    def put(line, y, color=(255, 255, 255), font_scale=0.65, thickness=2):
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
    
    # Main status
    put(f"Status: {status}", y0, color=color, font_scale=0.8, thickness=2)
    y0 += 35
    
    # Confidence score (large, prominent)
    conf_text = f"ID Confidence: {result.confidence:.3f}"
    put(conf_text, y0, color=color, font_scale=0.9, thickness=3)
    y0 += 40
    
    # Percentile rank
    put(f"Percentile Rank: {result.percentile_rank:.2f}%", y0)
    y0 += 28
    
    # Method
    put(f"Method: {result.method.upper()}", y0)
    y0 += 35
    
    # Detailed metrics
    put("Metrics:", y0, font_scale=0.6)
    y0 += 25
    
    for metric_name, value in result.metrics.items():
        # Format metric name nicely
        name = metric_name.replace('_', ' ').title()
        put(f"  {name}: {value:.4f}", y0, font_scale=0.5)
        y0 += 20
    
    # Instructions at bottom
    put("Press 'q' or ESC to quit", h - 20, font_scale=0.6)
    
    # Draw confidence bar
    bar_width = 300
    bar_height = 20
    bar_x = w - bar_width - 10
    bar_y = 10
    
    # Background bar (gray)
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
    
    # Confidence bar (colored)
    conf_width = int(bar_width * result.confidence)
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + conf_width, bar_y + bar_height), color, -1)
    
    # Border
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (255, 255, 255), 2)
    
    return img


def main():
    """Main function for ROS node."""
    rospy.init_node("image_distribution_evaluator")
    
    # ROS parameters
    dataset_dir = rospy.get_param("~dataset_dir", '/media/niagara/Extreme SSD/sandwichmaking/data/cut_new/subject1_cucumber_c1/1')
    query_image_path = rospy.get_param("~query_image", '/media/niagara/Extreme SSD/sandwichmaking/data/cut_new/subject1_cucumber_c1/1/1756336566002884349_rgb.png')  # Optional: file path
    query_image_path = None
    camera_topic = rospy.get_param("~camera_topic", "/camera/color/image_raw")  # ROS topic
    feature_extractor = rospy.get_param("~feature_extractor", "clip")
    threshold_percentile = rospy.get_param("~threshold_percentile", 5.0)
    output_file = rospy.get_param("~output_file", None)
    use_ros_topic = rospy.get_param("~use_ros_topic", True)  # Use ROS topic by default
    
    if dataset_dir is None:
        rospy.logerr("Parameter 'dataset_dir' is required")
        return
    
    # Load dataset
    print(f"📁 Loading dataset from: {dataset_dir}")
    dataset_images = load_images_from_directory(dataset_dir)
    if len(dataset_images) == 0:
        rospy.logerr(f"No images found in {dataset_dir}")
        return
    
    print(f"✅ Loaded {len(dataset_images)} images from dataset")
    
    # Initialize evaluator
    evaluator = ImageDistributionEvaluator(
        feature_extractor=feature_extractor,
        threshold_percentile=threshold_percentile
    )
    
    # Fit to dataset
    evaluator.fit_dataset(dataset_images, verbose=True)
    
    # Variable to store final result for saving
    final_result = None
    
    # Determine input source
    if use_ros_topic and query_image_path is None:
        # Real-time evaluation from ROS topic
        print(f"\n📡 Reading images from ROS topic: {camera_topic}")
        print("="*60)
        print("IN-DISTRIBUTION EVALUATION (Real-time)")
        print("="*60)
        print("Press 'q' or ESC to quit")
        print("="*60 + "\n")
        
        camera = CameraCapture(camera_topic)
        
        # Wait for first image
        rospy.loginfo("Waiting for camera images...")
        rospy.sleep(1.0)
        
        rate = rospy.Rate(10)  # 10 Hz update rate
        last_result = None
        
        while not rospy.is_shutdown():
            image, timestamp = camera.get_latest_image()
            
            if image is None:
                rate.sleep()
                continue
            
            # Evaluate current image
            try:
                result = evaluator.evaluate(image, return_metrics=True)
                final_result = result
                
                # Visualize
                display = visualize_id_confidence(image, result)
                cv2.imshow("In-Distribution Evaluator", display)
                
                # Print to console (throttled)
                if rospy.Time.now().to_sec() % 1.0 < 0.1:  # Print roughly once per second
                    print(f"ID Confidence: {result.confidence:.3f} | "
                          f"Status: {'IN' if result.is_in_distribution else 'OUT'} | "
                          f"Percentile: {result.percentile_rank:.1f}%")
                
            except Exception as e:
                rospy.logwarn(f"Evaluation error: {e}")
            
            # Check for quit
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # 'q' or ESC
                break
            
            rate.sleep()
        
        cv2.destroyAllWindows()
        
        # Print final results
        if final_result:
            print("\n" + "="*60)
            print("📊 FINAL IN-DISTRIBUTION EVALUATION RESULTS")
            print("="*60)
            print(f"Method: {final_result.method.upper()}")
            print(f"In Distribution: {'✅ YES' if final_result.is_in_distribution else '❌ NO'}")
            print(f"Confidence: {final_result.confidence:.4f} (0 = OOD, 1 = fully in distribution)")
            print(f"Percentile Rank: {final_result.percentile_rank:.2f}%")
            print("\nDetailed Metrics:")
            for metric_name, value in final_result.metrics.items():
                print(f"  {metric_name}: {value:.6f}")
            print("="*60)
    
    else:
        # Single image evaluation from file
        if query_image_path is None:
            rospy.logerr("Either 'query_image' or 'use_ros_topic:=True' must be provided")
            return
        
        print(f"📷 Loading query image: {query_image_path}")
        query_image = cv2.imread(query_image_path)
        if query_image is None:
            rospy.logerr(f"Failed to load query image: {query_image_path}")
            return
        
        print(f"✅ Loaded query image: {query_image.shape}")
        
        # Evaluate query image
        print("\n🔍 Evaluating query image...")
        result = evaluator.evaluate(query_image, return_metrics=True)
        final_result = result
        
        # Visualize
        display = visualize_id_confidence(query_image, result)
        cv2.imshow("In-Distribution Evaluator", display)
        print("\nPress any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        # Print results
        print("\n" + "="*60)
        print("📊 IN-DISTRIBUTION EVALUATION RESULTS")
        print("="*60)
        print(f"Method: {result.method.upper()}")
        print(f"In Distribution: {'✅ YES' if result.is_in_distribution else '❌ NO'}")
        print(f"Confidence: {result.confidence:.4f} (0 = OOD, 1 = fully in distribution)")
        print(f"Percentile Rank: {result.percentile_rank:.2f}%")
        print("\nDetailed Metrics:")
        for metric_name, value in result.metrics.items():
            print(f"  {metric_name}: {value:.6f}")
        print("="*60)
    
    # Save results if requested
    if output_file and final_result:
        results_dict = {
            'is_in_distribution': final_result.is_in_distribution,
            'confidence': final_result.confidence,
            'percentile_rank': final_result.percentile_rank,
            'method': final_result.method,
            'metrics': final_result.metrics
        }
        with open(output_file, 'w') as f:
            json.dump(results_dict, f, indent=2)
        print(f"\n💾 Results saved to: {output_file}")


if __name__ == "__main__":
    main()
