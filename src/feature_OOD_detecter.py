#!/usr/bin/env python3
import json
import threading
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

class FeatureExtractor:
    def __init__(self, name: str, device: str = "cuda"):
        self.name = name.lower()
        self.device = device
        self._init_model()

    def _init_model(self):
        if self.name.startswith("clip"):
            import torch
            from transformers import CLIPModel, CLIPProcessor
            self.torch = torch
            self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
            self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            self.model.eval()
        elif self.name.startswith("dinov2"):
            import torch
            self.torch = torch
            self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(self.device)
            self.model.eval()
            self.processor = None
        else:
            raise ValueError(f"Unknown extractor: {self.name}")

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        if self.name.startswith("clip"):
            return self._clip(bgr)
        elif self.name.startswith("dinov2"):
            return self._dinov2(bgr)
        raise RuntimeError("unreachable")

    def _clip(self, bgr: np.ndarray) -> np.ndarray:
        from PIL import Image
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        inputs = self.processor(images=pil, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.no_grad():
            feat = self.model.get_image_features(**inputs)
        feat = feat[0].detach().cpu().numpy().astype(np.float32)
        feat /= (np.linalg.norm(feat) + 1e-9)
        return feat

    def _dinov2(self, bgr: np.ndarray) -> np.ndarray:
        import torch
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(rgb).float() / 255.0
        x = x.permute(2, 0, 1).unsqueeze(0).to(self.device)
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1,3,1,1)
        std  = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1,3,1,1)
        x = (x - mean) / std
        with torch.no_grad():
            y = self.model(x)
        feat = y[0].detach().cpu().numpy().astype(np.float32)
        feat /= (np.linalg.norm(feat) + 1e-9)
        return feat

class Calibrator:
    """
    Confidence = 1 - CDF(knn_distance).
    Where CDF is empirical CDF from ID holdout distances.
    """
    def __init__(self, calib_json: str):
        with open(calib_json, "r") as f:
            calib = json.load(f)
        self.k = int(calib["k"])
        self.sorted_d = np.array(calib["knn_dist_sorted"], dtype=np.float32)
        self.th_p95 = float(calib["threshold_p95"])
        self.th_p99 = float(calib["threshold_p99"])
        self.extractor_name = calib["extractor"]

    def cdf(self, d: float) -> float:
        # fraction <= d
        return float(np.searchsorted(self.sorted_d, d, side="right") / len(self.sorted_d))

    def confidence(self, d: float) -> float:
        # typicality -> high confidence when distance is small
        return float(1.0 - self.cdf(d))

    def is_in_distribution(self, d: float, mode: str = "p95") -> bool:
        th = self.th_p95 if mode == "p95" else self.th_p99
        return d <= th

class CameraCapture:
    def __init__(self, topic_name="/camera/color/image_raw"):
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.latest_image = None
        self.subscriber = rospy.Subscriber(topic_name, Image, self._cb, queue_size=1)

    def _cb(self, msg):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            with self.lock:
                self.latest_image = img
        except Exception as e:
            rospy.logwarn(f"cv_bridge error: {e}")

    def get(self) -> Optional[np.ndarray]:
        with self.lock:
            return None if self.latest_image is None else self.latest_image.copy()

def visualize(image: np.ndarray, conf: float, d: float, is_id: bool, mode: str) -> np.ndarray:
    img = image.copy()
    h, w = img.shape[:2]
    color = (0, 255, 0) if is_id else (0, 0, 255)
    status = "IN" if is_id else "OUT"

    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 90), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, img, 0.5, 0, img)

    cv2.putText(img, f"Status: {status} ({mode})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(img, f"Confidence: {conf:.3f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(img, f"kNN dist: {d:.4f}", (10, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    # bar
    bar_w, bar_h = 300, 18
    x0, y0 = w - bar_w - 10, 10
    cv2.rectangle(img, (x0, y0), (x0 + bar_w, y0 + bar_h), (60, 60, 60), -1)
    cv2.rectangle(img, (x0, y0), (x0 + int(bar_w * conf), y0 + bar_h), color, -1)
    cv2.rectangle(img, (x0, y0), (x0 + bar_w, y0 + bar_h), (255,255,255), 2)

    return img

def main():
    rospy.init_node("id_evaluator_knn")

    index_dir = rospy.get_param("~index_dir", "/home/niagara/detachable-sensors/src/logs")  # directory containing faiss.index and calib.json
    camera_topic = rospy.get_param("~camera_topic", "/camera/color/image_raw")
    device = rospy.get_param("~device", "cuda")
    threshold_mode = rospy.get_param("~threshold_mode", "p95")  # p95 or p99

    index_dir = Path(index_dir)
    calib_path = index_dir / "calib.json"
    faiss_path = index_dir / "faiss.index"
    if not calib_path.exists() or not faiss_path.exists():
        rospy.logerr(f"Missing calib or index in {index_dir}")
        return

    # Load FAISS + calibration
    import faiss
    index = faiss.read_index(str(faiss_path))
    calib = Calibrator(str(calib_path))
    extractor = FeatureExtractor(calib.extractor_name, device=device)

    cap = CameraCapture(camera_topic)
    rate = rospy.Rate(10)

    while not rospy.is_shutdown():
        img = cap.get()
        if img is None:
            rate.sleep()
            continue

        try:
            feat = extractor(img).astype(np.float32)[None, :]
            D, _ = index.search(feat, calib.k)  # squared L2
            d = float(np.sqrt(np.maximum(D, 0.0)).mean())
            conf = calib.confidence(d)
            is_id = calib.is_in_distribution(d, mode=threshold_mode)

            disp = visualize(img, conf, d, is_id, threshold_mode)
            cv2.imshow("ID Evaluator (kNN calibrated)", disp)

        except Exception as e:
            rospy.logwarn(f"eval error: {e}")

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break
        rate.sleep()

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()