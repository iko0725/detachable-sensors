#!/usr/bin/env python3
"""
Object Segmentation-Based Viewpoint Selector (Surface Coverage IG / NBV)

Uses segmentation masks to compute information gain based on:
- Visible surface coverage (classic NBV)
- Expected newly observed surface area
- Entropy reduction in occupancy/visibility
- VLM-based semantic confidence (optional)

This method is BETTER for:
- 3D reconstruction tasks
- Complete object understanding
- Grasping/manipulation planning
- Surface exploration

Confidence Logic:
- YOLO confidence: How confident the detector is that it found the object (0-1)
- VLM confidence: How well the object matches your semantic query (0-1)
- Combined confidence: 70% VLM + 30% YOLO (when VLM available)
  → Used in IG calculation to weight observations

Usage:
  # Without VLM (YOLO confidence only)
  rosrun detachable_sensors object_segmentation_viewpoint_selector.py _object_class:=keyboard
  
  # With VLM semantic confidence
  rosrun detachable_sensors object_segmentation_viewpoint_selector.py \
    _object_class:=keyboard \
    _vlm_type:=clip \
    _vlm_query:="Is the keyboard fully visible?"
  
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
# VLM Evaluator
# ----------------------------------------

class VLMEvaluator:
    """
    Vision Language Model evaluator for semantic confidence scoring.
    
    Supports:
    - CLIP (OpenAI) - fast, good for similarity
    - LLaVA / InstructBLIP - better for complex queries
    - GPT-4V (if API available)
    """
    def __init__(self, vlm_type: str = "clip", query: str = None):
        self.vlm_type = vlm_type.lower()
        self.query = query
        self.model = None
        self.processor = None
        self.available = False
        
        if query is None:
            print("⚠️  No VLM query provided, using YOLO confidence only")
            return
        
        # Try CLIP first (fastest, most common)
        if vlm_type == "clip":
            try:
                import torch
                from transformers import CLIPProcessor, CLIPModel
                self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
                self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                self.available = True
                print("✅ Loaded CLIP for VLM-based confidence")
            except ImportError:
                print("⚠️  CLIP not available. Install: pip install transformers torch")
            except Exception as e:
                print(f"⚠️  CLIP loading failed: {e}")
        
        # Try LLaVA (better for complex queries)
        elif vlm_type in ["llava", "instructblip"]:
            try:
                from transformers import LlavaProcessor, LlavaForConditionalGeneration
                # Use smaller model for speed
                model_name = "llava-hf/llava-1.5-7b-hf" if vlm_type == "llava" else "Salesforce/instructblip-vicuna-7b"
                self.model = LlavaForConditionalGeneration.from_pretrained(model_name)
                self.processor = LlavaProcessor.from_pretrained(model_name)
                self.available = True
                print(f"✅ Loaded {vlm_type.upper()} for VLM-based confidence")
            except ImportError:
                print(f"⚠️  {vlm_type.upper()} not available. Install: pip install transformers torch")
            except Exception as e:
                print(f"⚠️  {vlm_type.upper()} loading failed: {e}")
    
    def evaluate(self, image: np.ndarray, query: str = None) -> float:
        """
        Evaluate image against query using VLM.
        Returns confidence score [0, 1] indicating how well image matches query.
        """
        if not self.available or self.model is None:
            return 0.5  # Neutral if VLM not available
        
        query_text = query if query else self.query
        if query_text is None:
            return 0.5
        
        try:
            if self.vlm_type == "clip":
                return self._evaluate_clip(image, query_text)
            elif self.vlm_type in ["llava", "instructblip"]:
                return self._evaluate_llava(image, query_text)
        except Exception as e:
            rospy.logwarn(f"VLM evaluation failed: {e}")
            return 0.5
    
    def _evaluate_clip(self, image: np.ndarray, query: str) -> float:
        """
        Evaluate using CLIP (similarity-based).
        
        Uses contrastive queries: positive (user query) vs negative (opposite).
        This fixes the issue where single-query softmax always returns 1.0.
        """
        import torch
        from PIL import Image
        
        # Convert to PIL
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # Create contrastive queries for better scoring
        # Positive: user's query
        # Negative: opposite/less desirable state
        positive_query = query
        
        # Generate negative query (opposite of positive)
        if "visible" in query.lower() or "fully" in query.lower():
            negative_query = query.lower().replace("fully visible", "partially visible or occluded").replace("visible", "not visible or occluded")
        else:
            negative_query = f"not {query.lower()}"
        
        # Process both queries (CLIP needs multiple queries for meaningful softmax)
        text_queries = [positive_query, negative_query]
        inputs = self.processor(text=text_queries, images=pil_image, return_tensors="pt", padding=True)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits_per_image = outputs.logits_per_image  # Shape: [1, 2] (image vs 2 text queries)
            
            # Get similarity scores
            positive_sim = logits_per_image[0][0].item()  # Image-query similarity
            negative_sim = logits_per_image[0][1].item()  # Image-negative similarity
            
            # Normalize using softmax (probability that image matches positive query)
            logits = torch.tensor([[positive_sim, negative_sim]])
            probs = torch.softmax(logits, dim=1)
            confidence = float(probs[0][0].item())  # Probability of positive match
            
        return confidence
    
    def _evaluate_llava(self, image: np.ndarray, query: str) -> float:
        """Evaluate using LLaVA (generative, can answer yes/no questions)"""
        import torch
        from PIL import Image
        
        # Convert to PIL
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # Format query
        prompt = f"USER: <image>\n{query} Answer with a single number between 0 and 1, where 1 means yes/fully visible/good, and 0 means no/not visible/bad.\nASSISTANT:"
        
        inputs = self.processor(images=pil_image, text=prompt, return_tensors="pt")
        
        with torch.no_grad():
            generate_ids = self.model.generate(**inputs, max_length=50)
            response = self.processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        
        # Extract confidence from response
        # Look for number between 0 and 1
        import re
        numbers = re.findall(r'0\.\d+|1\.0|0|1', response)
        if numbers:
            confidence = float(numbers[-1])  # Take last number found
            confidence = np.clip(confidence, 0.0, 1.0)
        else:
            # Fallback: look for yes/no
            response_lower = response.lower()
            if 'yes' in response_lower or 'good' in response_lower or 'visible' in response_lower:
                confidence = 0.8
            elif 'no' in response_lower or 'bad' in response_lower or 'not' in response_lower:
                confidence = 0.2
            else:
                confidence = 0.5
        
        return confidence


# ----------------------------------------
# Segmentation detection
# ----------------------------------------

@dataclass
class SegmentationDetection:
    """Segmentation mask and metadata"""
    mask: np.ndarray  # Binary mask (H, W) or (H, W, 1)
    bbox_xywh: Tuple[int, int, int, int]  # (x, y, w, h)
    confidence: float  # Detection confidence (YOLO)
    vlm_confidence: float = 0.0  # VLM-based semantic confidence
    class_id: int = 0
    area_pixels: int = 0  # Number of pixels in mask


class VLMEvaluator:
    """
    Vision Language Model evaluator for semantic confidence scoring.
    
    Supports:
    - CLIP (OpenAI) - fast, good for similarity
    - LLaVA / InstructBLIP - better for complex queries
    - GPT-4V (if API available)
    """
    def __init__(self, vlm_type: str = "clip", query: str = None):
        self.vlm_type = vlm_type.lower()
        self.query = query
        self.model = None
        self.processor = None
        self.available = False
        
        if query is None:
            print("⚠️  No VLM query provided, using YOLO confidence only")
            return
        
        # Try CLIP first (fastest, most common)
        if vlm_type == "clip":
            try:
                import torch
                from transformers import CLIPProcessor, CLIPModel
                self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
                self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                self.available = True
                print("✅ Loaded CLIP for VLM-based confidence")
            except ImportError:
                print("⚠️  CLIP not available. Install: pip install transformers torch")
            except Exception as e:
                print(f"⚠️  CLIP loading failed: {e}")
        
        # Try LLaVA (better for complex queries)
        elif vlm_type in ["llava", "instructblip"]:
            try:
                from transformers import LlavaProcessor, LlavaForConditionalGeneration
                # Use smaller model for speed
                model_name = "llava-hf/llava-1.5-7b-hf" if vlm_type == "llava" else "Salesforce/instructblip-vicuna-7b"
                self.model = LlavaForConditionalGeneration.from_pretrained(model_name)
                self.processor = LlavaProcessor.from_pretrained(model_name)
                self.available = True
                print(f"✅ Loaded {vlm_type.upper()} for VLM-based confidence")
            except ImportError:
                print(f"⚠️  {vlm_type.upper()} not available. Install: pip install transformers torch")
            except Exception as e:
                print(f"⚠️  {vlm_type.upper()} loading failed: {e}")
    
    def evaluate(self, image: np.ndarray, query: str = None) -> float:
        """
        Evaluate image against query using VLM.
        Returns confidence score [0, 1] indicating how well image matches query.
        """
        if not self.available or self.model is None:
            return 0.5  # Neutral if VLM not available
        
        query_text = query if query else self.query
        if query_text is None:
            return 0.5
        
        try:
            if self.vlm_type == "clip":
                return self._evaluate_clip(image, query_text)
            elif self.vlm_type in ["llava", "instructblip"]:
                return self._evaluate_llava(image, query_text)
        except Exception as e:
            rospy.logwarn(f"VLM evaluation failed: {e}")
            return 0.5
    
    def _evaluate_clip(self, image: np.ndarray, query: str) -> float:
        """
        Evaluate using CLIP (similarity-based).
        
        Uses contrastive queries: positive (user query) vs negative (opposite).
        This fixes the issue where single-query softmax always returns 1.0.
        """
        import torch
        from PIL import Image
        
        # Convert to PIL
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # Create contrastive queries for better scoring
        # Positive: user's query
        # Negative: opposite/less desirable state
        positive_query = query
        
        # Generate negative query (opposite of positive)
        if "visible" in query.lower() or "fully" in query.lower():
            negative_query = query.lower().replace("fully visible", "partially visible or occluded").replace("visible", "not visible or occluded")
        else:
            negative_query = f"not {query.lower()}"
        
        # Process both queries (CLIP needs multiple queries for meaningful softmax)
        text_queries = [positive_query, negative_query]
        inputs = self.processor(text=text_queries, images=pil_image, return_tensors="pt", padding=True)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits_per_image = outputs.logits_per_image  # Shape: [1, 2] (image vs 2 text queries)
            
            # Get similarity scores
            positive_sim = logits_per_image[0][0].item()  # Image-query similarity
            negative_sim = logits_per_image[0][1].item()  # Image-negative similarity
            
            # Normalize using softmax (probability that image matches positive query)
            logits = torch.tensor([[positive_sim, negative_sim]])
            probs = torch.softmax(logits, dim=1)
            confidence = float(probs[0][0].item())  # Probability of positive match
            
        return confidence
    
    def _evaluate_llava(self, image: np.ndarray, query: str) -> float:
        """Evaluate using LLaVA (generative, can answer yes/no questions)"""
        import torch
        from PIL import Image
        
        # Convert to PIL
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # Format query
        prompt = f"USER: <image>\n{query} Answer with a single number between 0 and 1, where 1 means yes/fully visible/good, and 0 means no/not visible/bad.\nASSISTANT:"
        
        inputs = self.processor(images=pil_image, text=prompt, return_tensors="pt")
        
        with torch.no_grad():
            generate_ids = self.model.generate(**inputs, max_length=50)
            response = self.processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        
        # Extract confidence from response
        # Look for number between 0 and 1
        import re
        numbers = re.findall(r'0\.\d+|1\.0|0|1', response)
        if numbers:
            confidence = float(numbers[-1])  # Take last number found
            confidence = np.clip(confidence, 0.0, 1.0)
        else:
            # Fallback: look for yes/no
            response_lower = response.lower()
            if 'yes' in response_lower or 'good' in response_lower or 'visible' in response_lower:
                confidence = 0.8
            elif 'no' in response_lower or 'bad' in response_lower or 'not' in response_lower:
                confidence = 0.2
            else:
                confidence = 0.5
        
        return confidence


class SegmentationDetector:
    """
    Detects objects using YOLO segmentation (YOLOv8-seg).
    Falls back to bounding box if segmentation not available.
    Can optionally use VLM for semantic confidence scoring.
    """
    def __init__(self, object_class_name: str = "keyboard", vlm_evaluator: Optional[VLMEvaluator] = None):
        self.object_class_name = object_class_name.lower()
        self.target_class_id = CLASS_NAME_TO_ID.get(self.object_class_name, 0)
        self.vlm_evaluator = vlm_evaluator
        
        self.yolo_seg_model = None
        self.yolo_bbox_model = None  # Fallback
        self.detector_type = "NONE"
        
        # Try YOLO segmentation first (best for surface coverage)
        try:
            from ultralytics import YOLO
            # Try segmentation model
            try:
                self.yolo_seg_model = YOLO('yolov8n-seg.pt')  # nano segmentation
                self.detector_type = "YOLOv8-Seg"
                print(f"✅ Loaded YOLOv8-Seg for {object_class_name} (surface coverage)")
            except Exception as e:
                rospy.logwarn(f"YOLOv8-seg not available: {e}")
                # Fallback to regular YOLO (bbox only)
                model_path = os.path.join(os.path.dirname(__file__), 'yolov9t.pt')
                if os.path.exists(model_path):
                    self.yolo_bbox_model = YOLO(model_path)
                else:
                    self.yolo_bbox_model = YOLO('yolov8n.pt')
                self.detector_type = "YOLOv8-BBox"
                print(f"⚠️  Using YOLOv8-BBox (no segmentation) for {object_class_name}")
        except ImportError:
            raise RuntimeError("ultralytics not installed. Install with: pip install ultralytics")
        
        if self.detector_type == "NONE":
            raise RuntimeError(f"No detector available for {object_class_name}")
    
    def detect(self, image_bgr: np.ndarray) -> Optional[SegmentationDetection]:
        """Detect object with segmentation mask"""
        if self.yolo_seg_model is not None:
            return self._detect_segmentation(image_bgr)
        else:
            return self._detect_bbox_fallback(image_bgr)
    
    def _detect_segmentation(self, image_bgr: np.ndarray) -> Optional[SegmentationDetection]:
        """Detect using YOLO segmentation"""
        results = self.yolo_seg_model(image_bgr, classes=[self.target_class_id], verbose=False)
        if not results:
            return None
        
        best = None
        best_conf = -1.0
        
        for r in results:
            if r.masks is None:
                continue
            
            boxes = r.boxes
            masks = r.masks
            
            for i in range(len(boxes)):
                confidence = float(boxes[i].conf[0].cpu().numpy())
                if confidence > best_conf:
                    best_conf = confidence
                    
                    # Get bounding box
                    x1, y1, x2, y2 = boxes[i].xyxy[0].cpu().numpy()
                    bbox = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
                    
                    # Get segmentation mask
                    mask = masks[i].data[0].cpu().numpy()  # (H, W)
                    # Resize mask to image size if needed
                    h, w = image_bgr.shape[:2]
                    if mask.shape != (h, w):
                        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                        mask = mask.astype(bool)
                    else:
                        mask = mask.astype(bool)
                    
                    area_pixels = int(np.sum(mask))
                    
                    # Get VLM confidence if available
                    vlm_conf = 0.0
                    if self.vlm_evaluator is not None and self.vlm_evaluator.available:
                        # Crop image to bbox for VLM evaluation
                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                        cropped = image_bgr[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                        if cropped.size > 0:
                            vlm_conf = self.vlm_evaluator.evaluate(cropped)
                    
                    best = SegmentationDetection(
                        mask=mask,
                        bbox_xywh=bbox,
                        confidence=confidence,
                        vlm_confidence=vlm_conf,
                        class_id=self.target_class_id,
                        area_pixels=area_pixels
                    )
        
        return best
    
    def _detect_bbox_fallback(self, image_bgr: np.ndarray) -> Optional[SegmentationDetection]:
        """Fallback: use bbox as approximate mask"""
        results = self.yolo_bbox_model(image_bgr, classes=[self.target_class_id], verbose=False)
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
                    bbox = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
                    
                    # Create approximate mask from bbox
                    h, w = image_bgr.shape[:2]
                    mask = np.zeros((h, w), dtype=bool)
                    mask[int(y1):int(y2), int(x1):int(x2)] = True
                    area_pixels = int(np.sum(mask))
                    
                    # Get VLM confidence if available
                    vlm_conf = 0.0
                    if self.vlm_evaluator is not None and self.vlm_evaluator.available:
                        # Crop image to bbox for VLM evaluation
                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                        cropped = image_bgr[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                        if cropped.size > 0:
                            vlm_conf = self.vlm_evaluator.evaluate(cropped)
                    
                    best = SegmentationDetection(
                        mask=mask,
                        bbox_xywh=bbox,
                        confidence=confidence,
                        vlm_confidence=vlm_conf,
                        class_id=self.target_class_id,
                        area_pixels=area_pixels
                    )
        
        return best


# ----------------------------------------
# Surface Coverage IG Scorer
# ----------------------------------------

class SurfaceCoverageIGScorer:
    """
    Computes information gain based on visible surface coverage.
    
    State: Binary occupancy/visibility grid (which surface elements are observed)
    IG = Expected newly observed surface area / entropy reduction
    
    Methods:
    1. Coverage-based: IG = new_pixels / total_expected_pixels
    2. Entropy-based: IG = H(prior) - H(posterior) where H = entropy of visibility
    """
    
    def __init__(
        self,
        image_shape: Tuple[int, int],
        coverage_weight: float = 0.7,
        entropy_weight: float = 0.3,
    ):
        self.image_shape = image_shape
        self.coverage_weight = coverage_weight
        self.entropy_weight = entropy_weight
        
        # Track observed surface (binary mask: True = observed, False = unobserved)
        self.observed_mask = np.zeros(image_shape[:2], dtype=bool)
        
        # Track observation count per pixel (for entropy calculation)
        self.observation_count = np.zeros(image_shape[:2], dtype=int)
        
        # Track confidence-weighted observations
        self.confidence_sum = np.zeros(image_shape[:2], dtype=float)
        
        self.has_init = False
    
    def score_view(self, detection: SegmentationDetection, use_vlm_confidence: bool = True, 
                   vlm_weight: float = 0.7, yolo_weight: float = 0.3) -> Dict:
        """
        Compute IG for this view based on:
        1. New surface coverage (pixels not seen before)
        2. Entropy reduction (uncertainty reduction)
        3. Combined confidence (YOLO + VLM)
        
        Args:
            detection: Segmentation detection result
            use_vlm_confidence: Whether to use VLM confidence
            vlm_weight: Weight for VLM confidence when combining (default 0.7)
            yolo_weight: Weight for YOLO confidence when combining (default 0.3)
        """
        if detection is None:
            return {"ig": 0.0, "new_coverage": 0.0, "entropy_reduction": 0.0}
        
        mask = detection.mask
        
        # Combine YOLO and VLM confidence
        yolo_conf = detection.confidence
        vlm_conf = detection.vlm_confidence if detection.vlm_confidence > 0 else 0.0
        
        if use_vlm_confidence and vlm_conf > 0:
            # Weighted combination: VLM (semantic) + YOLO (detection)
            # VLM is more task-relevant, so give it higher weight
            confidence = vlm_weight * vlm_conf + yolo_weight * yolo_conf
            confidence_source = "Combined"
            has_vlm = True
        else:
            # Use YOLO only
            confidence = yolo_conf
            confidence_source = "YOLO"
            has_vlm = False
        
        # Ensure mask matches image shape
        h, w = self.image_shape[:2]
        if mask.shape != (h, w):
            mask_resized = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            mask = mask_resized.astype(bool)
        
        # 1. Coverage-based IG: New pixels observed
        new_pixels = np.logical_and(mask, ~self.observed_mask)
        new_coverage_count = np.sum(new_pixels)
        total_object_pixels = np.sum(mask)
        
        if total_object_pixels == 0:
            coverage_ig = 0.0
        else:
            # Normalize by object size (larger new coverage = higher IG)
            coverage_ig = new_coverage_count / max(total_object_pixels, 1.0)
        
        # 2. Entropy-based IG: Uncertainty reduction
        # Prior entropy: uncertainty about visibility
        # Posterior: after this observation
        
        # Simple entropy model: H = -sum(p * log(p))
        # For visibility: p(visible) = observation_count / max_observations
        # Higher observation count = lower uncertainty
        
        prior_entropy = self._compute_entropy()
        
        # Update observation counts (temporarily for entropy calculation)
        temp_obs_count = self.observation_count.copy()
        temp_obs_count[mask] += 1
        
        # Compute posterior entropy
        posterior_entropy = self._compute_entropy_given_counts(temp_obs_count)
        
        entropy_reduction = max(0.0, prior_entropy - posterior_entropy)
        
        # Normalize entropy reduction (typical range: 0-10)
        entropy_ig = min(entropy_reduction / 10.0, 1.0)
        
        # Combined IG
        total_ig = (self.coverage_weight * coverage_ig + 
                   self.entropy_weight * entropy_ig)
        
        # Scale by confidence (higher confidence = more reliable observation)
        total_ig *= confidence
        
        return {
            "ig": float(total_ig),
            "new_coverage": float(new_coverage_count),
            "coverage_ratio": float(coverage_ig),
            "entropy_reduction": float(entropy_reduction),
            "entropy_ig": float(entropy_ig),
            "total_object_pixels": int(total_object_pixels),
            "confidence": float(confidence),  # Combined or YOLO-only
            "confidence_source": confidence_source,
            "yolo_confidence": float(yolo_conf),
            "vlm_confidence": float(vlm_conf),
            "has_vlm": has_vlm,
        }
    
    def _compute_entropy(self) -> float:
        """Compute entropy of current visibility state"""
        return self._compute_entropy_given_counts(self.observation_count)
    
    def _compute_entropy_given_counts(self, obs_count: np.ndarray) -> float:
        """Compute entropy given observation counts"""
        # Normalize to probabilities
        max_obs = np.max(obs_count) if np.max(obs_count) > 0 else 1
        p_visible = obs_count.astype(float) / max_obs
        
        # Avoid log(0)
        p_visible = np.clip(p_visible, 1e-9, 1.0)
        
        # Entropy: H = -sum(p * log(p))
        entropy_per_pixel = -p_visible * np.log(p_visible)
        total_entropy = np.sum(entropy_per_pixel)
        
        return float(total_entropy)
    
    def update_belief(self, detection: SegmentationDetection):
        """
        Update observed surface after accepting a measurement (sequential NBV).
        """
        if detection is None:
            return
        
        mask = detection.mask
        confidence = detection.confidence
        
        # Ensure mask matches image shape
        h, w = self.image_shape[:2]
        if mask.shape != (h, w):
            mask_resized = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            mask = mask_resized.astype(bool)
        
        # Update observed mask
        self.observed_mask = np.logical_or(self.observed_mask, mask)
        
        # Update observation counts
        self.observation_count[mask] += 1
        
        # Update confidence-weighted observations
        self.confidence_sum[mask] += confidence
        
        self.has_init = True
    
    def get_coverage_stats(self) -> Dict:
        """Get statistics about current coverage"""
        total_observed = np.sum(self.observed_mask)
        total_pixels = self.observed_mask.size
        coverage_ratio = total_observed / total_pixels if total_pixels > 0 else 0.0
        
        return {
            "total_observed_pixels": int(total_observed),
            "total_pixels": int(total_pixels),
            "coverage_ratio": float(coverage_ratio),
        }


# ----------------------------------------
# Visualization
# ----------------------------------------

def draw_segmentation_and_info(image: np.ndarray, detection: Optional[SegmentationDetection],
                               ig_metrics: Dict, detector_type: str, object_class: str,
                               coverage_stats: Dict, vlm_query: str = None) -> np.ndarray:
    """Draw segmentation mask and evaluation info"""
    img = image.copy()
    h, w = img.shape[:2]
    
    if detection is not None:
        # Draw segmentation mask (semi-transparent overlay)
        mask = detection.mask
        if mask.shape != (h, w):
            mask_resized = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            mask = mask_resized.astype(bool)
        
        # Color overlay (green with transparency)
        overlay = img.copy()
        overlay[mask] = [0, 255, 0]  # Green
        img = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)
        
        # Draw bbox
        x, y, bw, bh = detection.bbox_xywh
        cv2.rectangle(img, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        
        # Show both confidences on bbox
        yolo_conf = detection.confidence
        vlm_conf = detection.vlm_confidence if detection.vlm_confidence > 0 else 0.0
        
        if vlm_conf > 0:
            label = f"{object_class} YOLO:{yolo_conf:.2f} VLM:{vlm_conf:.2f}"
        else:
            label = f"{object_class} YOLO:{yolo_conf:.2f}"
        cv2.putText(img, label, (x, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Overlay text
    y0 = 30
    def put(line, y):
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    
    ig = ig_metrics.get("ig", 0.0) if ig_metrics else 0.0
    new_cov = ig_metrics.get("new_coverage", 0.0) if ig_metrics else 0.0
    cov_ratio = coverage_stats.get("coverage_ratio", 0.0)
    
    # Get both confidences
    yolo_conf = ig_metrics.get("yolo_confidence", 0.0) if ig_metrics else 0.0
    vlm_conf = ig_metrics.get("vlm_confidence", 0.0) if ig_metrics else 0.0
    combined_conf = ig_metrics.get("confidence", 0.0) if ig_metrics else 0.0
    conf_source = ig_metrics.get("confidence_source", "YOLO") if ig_metrics else "YOLO"
    has_vlm = ig_metrics.get("has_vlm", False) if ig_metrics else False
    
    put(f"Detector: {detector_type} | {object_class}", y0); y0 += 28
    if vlm_query:
        put(f"VLM Query: {vlm_query[:50]}...", y0); y0 += 28
    put(f"IG (surface): {ig:.3f}", y0); y0 += 28
    put(f"YOLO Conf: {yolo_conf:.2f}", y0); y0 += 28
    if has_vlm:
        put(f"VLM Conf: {vlm_conf:.2f}", y0); y0 += 28
        put(f"Combined: {combined_conf:.2f} (70% VLM + 30% YOLO)", y0); y0 += 28
    put(f"New coverage: {new_cov:.0f} px", y0); y0 += 28
    put(f"Total coverage: {cov_ratio*100:.1f}%", y0); y0 += 28
    put("SPACE: Capture | Q/ESC: Finish", h - 20)
    
    return img


# ----------------------------------------
# Main
# ----------------------------------------

def main():
    rospy.init_node('object_segmentation_viewpoint_selector', anonymous=True)
    
    camera_topic = rospy.get_param("~camera_topic", "/camera/color/image_raw")
    save_dir = rospy.get_param("~save_dir", "object_segmentation_viewpoints")
    object_class = rospy.get_param("~object_class", "keyboard")
    
    # VLM parameters
    vlm_type = rospy.get_param("~vlm_type", "clip")  # "clip", "llava", or None
    vlm_query = rospy.get_param("~vlm_query", "Is the keyboard fully visible?")  # e.g., "Is the keyboard fully visible?"
    use_vlm_confidence = rospy.get_param("~use_vlm_confidence", True)
    
    os.makedirs(save_dir, exist_ok=True)
    
    print("=" * 70)
    print("Object Segmentation-Based Viewpoint Selector (Surface Coverage IG)")
    print("=" * 70)
    print(f"Target object: {object_class}")
    print(f"Camera topic: {camera_topic}")
    print(f"Save directory: {save_dir}")
    print("\nMethod: Surface Coverage Information Gain")
    print("  - IG based on newly observed surface area")
    print("  - Entropy reduction in visibility")
    print("  - Sequential NBV (belief updates after each capture)")
    if vlm_query:
        print(f"  - VLM-based semantic confidence: {vlm_type}")
        print(f"  - VLM Query: \"{vlm_query}\"")
        print("\nConfidence Logic:")
        print("  - YOLO confidence: Detection quality (how sure YOLO is about detection)")
        print("  - VLM confidence: Semantic match (how well object matches your query)")
        print("  - Combined: 70% VLM + 30% YOLO (used in IG calculation)")
        print("  - Both shown simultaneously for comparison")
    print("=" * 70)
    print("Instructions:")
    print("  - Press SPACE to capture current image")
    print("  - Press 'q' or ESC to finish and analyze")
    print("=" * 70 + "\n")
    
    # Initialize VLM if query provided
    vlm_evaluator = None
    if vlm_query:
        try:
            vlm_evaluator = VLMEvaluator(vlm_type=vlm_type, query=vlm_query)
        except Exception as e:
            print(f"⚠️  VLM initialization failed: {e}")
            print("   Continuing with YOLO confidence only")
    
    try:
        camera = CameraCapture(camera_topic)
        detector = SegmentationDetector(object_class_name=object_class, vlm_evaluator=vlm_evaluator)
    except Exception as e:
        print(f"❌ Error initializing detector: {e}")
        return
    
    # Get image shape from first frame
    rospy.loginfo("Waiting for camera images...")
    rospy.sleep(1.0)
    
    test_image, _ = camera.get_latest_image()
    if test_image is None:
        print("❌ No camera images available")
        return
    
    image_shape = test_image.shape
    ig_scorer = SurfaceCoverageIGScorer(image_shape=image_shape)
    
    captured: List[Tuple[ImageCapture, Dict]] = []
    viewpoint_id = 0
    
    cv2.namedWindow("Segmentation Viewpoint Selector", cv2.WINDOW_NORMAL)
    
    try:
        while not rospy.is_shutdown():
            image, _ = camera.get_latest_image()
            if image is None:
                rospy.sleep(0.05)
                continue
            
            detection = detector.detect(image)
            coverage_stats = ig_scorer.get_coverage_stats()
            
            ig_metrics = {"ig": 0.0, "new_coverage": 0.0}
            if detection is not None:
                ig_metrics = ig_scorer.score_view(detection, use_vlm_confidence=use_vlm_confidence)
            
            display = draw_segmentation_and_info(image, detection, ig_metrics,
                                                detector.detector_type, object_class, coverage_stats)
            cv2.imshow("Segmentation Viewpoint Selector", display)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' ') or key == 32:
                if detection is None:
                    print("⚠️  No detection. Not capturing.")
                    continue
                
                viewpoint_id += 1
                timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                
                ig_metrics = ig_scorer.score_view(detection, use_vlm_confidence=use_vlm_confidence)
                ig_value = ig_metrics["ig"]
                
                filename = os.path.join(save_dir, f"viewpoint_{viewpoint_id:03d}_{timestamp_str}.jpg")
                cv2.imwrite(filename, image)
                
                capture = ImageCapture(
                    image=image.copy(),
                    timestamp=timestamp_str,
                    viewpoint_id=viewpoint_id,
                    score=float(ig_value),
                    metrics={"ig": ig_metrics, "detector": detector.detector_type, 
                            "object_class": object_class, "coverage": coverage_stats}
                )
                captured.append((capture, {"ig": ig_metrics, "filename": filename}))
                
                # Update belief (sequential NBV)
                ig_scorer.update_belief(detection)
                updated_coverage = ig_scorer.get_coverage_stats()
                
                conf_source = ig_metrics.get("confidence_source", "YOLO")
                conf_value = ig_metrics.get("confidence", 0.0)
                print(f"✅ Captured viewpoint {viewpoint_id} | IG: {ig_value:.3f} | "
                      f"New: {ig_metrics.get('new_coverage', 0):.0f}px | "
                      f"Coverage: {updated_coverage['coverage_ratio']*100:.1f}% | "
                      f"Conf ({conf_source}): {conf_value:.2f} | {detector.detector_type}")
            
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
    
    print("=" * 110)
    print(f"Viewpoint Analysis Results (Object: {object_class}, Surface Coverage IG)")
    if vlm_query:
        print(f"VLM Query: \"{vlm_query}\"")
    print("=" * 110)
    
    # Check if any captures have VLM
    has_any_vlm = any(cap.metrics["ig"].get("has_vlm", False) for cap, _ in captured)
    
    if has_any_vlm:
        print(f"{'Rank':<6} {'ID':<6} {'IG':<10} {'NewPx':<10} {'Coverage%':<12} {'YOLO':<8} {'VLM':<8} {'Combined':<8}")
        print("-" * 110)
        for rank, (cap, extra) in enumerate(captured, 1):
            ig = cap.score
            new_px = cap.metrics["ig"].get("new_coverage", 0.0)
            coverage = cap.metrics.get("coverage", {}).get("coverage_ratio", 0.0) * 100
            yolo_conf = cap.metrics["ig"].get("yolo_confidence", 0.0)
            vlm_conf = cap.metrics["ig"].get("vlm_confidence", 0.0)
            combined_conf = cap.metrics["ig"].get("confidence", 0.0)
            print(f"{rank:<6} {cap.viewpoint_id:<6} {ig:<10.3f} {new_px:<10.0f} {coverage:<12.1f} "
                  f"{yolo_conf:<8.2f} {vlm_conf:<8.2f} {combined_conf:<8.2f}")
    else:
        print(f"{'Rank':<6} {'ID':<6} {'IG':<10} {'NewPx':<10} {'Coverage%':<12} {'YOLO':<8}")
        print("-" * 110)
        for rank, (cap, extra) in enumerate(captured, 1):
            ig = cap.score
            new_px = cap.metrics["ig"].get("new_coverage", 0.0)
            coverage = cap.metrics.get("coverage", {}).get("coverage_ratio", 0.0) * 100
            yolo_conf = cap.metrics["ig"].get("yolo_confidence", 0.0)
            print(f"{rank:<6} {cap.viewpoint_id:<6} {ig:<10.3f} {new_px:<10.0f} {coverage:<12.1f} {yolo_conf:<8.2f}")
    
    best_cap, best_extra = captured[0]
    final_coverage = ig_scorer.get_coverage_stats()
    
    print("=" * 110 + "\n")
    print(f"🏆 BEST VIEWPOINT (Object: {object_class}):")
    print(f"   Viewpoint ID: {best_cap.viewpoint_id}")
    print(f"   IG (surface coverage): {best_cap.score:.3f}")
    print(f"   New coverage: {best_cap.metrics['ig'].get('new_coverage', 0):.0f} pixels")
    print(f"   Backend: {best_cap.metrics['detector']}")
    print(f"   Final total coverage: {final_coverage['coverage_ratio']*100:.1f}%")
    
    # Show both confidences
    yolo_conf = best_cap.metrics["ig"].get("yolo_confidence", 0.0)
    vlm_conf = best_cap.metrics["ig"].get("vlm_confidence", 0.0)
    combined_conf = best_cap.metrics["ig"].get("confidence", 0.0)
    has_vlm = best_cap.metrics["ig"].get("has_vlm", False)
    
    print(f"   Confidence scores:")
    print(f"     - YOLO (detection): {yolo_conf:.2f}")
    if has_vlm:
        print(f"     - VLM (semantic): {vlm_conf:.2f}")
        print(f"     - Combined (70% VLM + 30% YOLO): {combined_conf:.2f}")
    
    print(f"   Saved image: {best_extra['filename']}")
    
    # Save annotated best
    best_det = detector.detect(best_cap.image)
    best_metrics = best_cap.metrics["ig"]
    best_coverage = best_cap.metrics.get("coverage", {})
    best_annot = draw_segmentation_and_info(best_cap.image, best_det, best_metrics,
                                           detector.detector_type, object_class, best_coverage, vlm_query)
    best_filename = os.path.join(save_dir, f"BEST_viewpoint_{best_cap.viewpoint_id:03d}.jpg")
    cv2.imwrite(best_filename, best_annot)
    print(f"   ✅ Best annotated image saved: {best_filename}")
    
    # Display best
    cv2.namedWindow("Best Viewpoint (Surface Coverage)", cv2.WINDOW_NORMAL)
    cv2.imshow("Best Viewpoint (Surface Coverage)", best_annot)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    print("\n✅ Done.")
    print("\n📚 Method Comparison:")
    print("  Keypoint IG: Better for pose estimation, tracking")
    print("  Surface Coverage IG: Better for 3D reconstruction, complete object understanding")


if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        pass
