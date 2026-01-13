#!/usr/bin/env python3
"""
Build an embedding cache + FAISS index + ID calibration stats.

Outputs:
  - embeddings.npy (N x D, float32)
  - paths.json (N paths)
  - faiss.index
  - calib.json (empirical CDF stats + thresholds)
"""

import os
import json
import glob
import random
from pathlib import Path
from typing import List, Tuple, Dict

import cv2
import numpy as np

def list_images(root: str) -> List[str]:
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    paths = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(root, f"**/*{ext}"), recursive=True))
    paths = sorted(paths)
    return paths

def read_bgr(path: str):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return img

class FeatureExtractor:
    """
    Plug-and-play feature extractor.
    Default: CLIP ViT-B/32.
    """
    def __init__(self, name: str = "clip_vitb32", device: str = "cuda"):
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
            # dinov2 via torch.hub (Meta) is common; depends on your env.
            # If you prefer HF, swap in Dinov2Model.
            import torch
            self.torch = torch
            self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(self.device)
            self.model.eval()
            self.processor = None
        else:
            raise ValueError(f"Unknown extractor: {self.name}")

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        if bgr is None:
            raise ValueError("Empty image")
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
            feat = self.model.get_image_features(**inputs)  # (1, D)
        feat = feat[0].detach().cpu().numpy().astype(np.float32)
        feat /= (np.linalg.norm(feat) + 1e-9)
        return feat

    def _dinov2(self, bgr: np.ndarray) -> np.ndarray:
        # Minimal preprocess for DINOv2.
        # For best results, use official transforms; this is a reasonable baseline.
        import torch
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(rgb).float() / 255.0  # HWC
        x = x.permute(2, 0, 1).unsqueeze(0)        # 1CHW
        x = x.to(self.device)
        # normalize ImageNet-ish
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1,3,1,1)
        std  = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1,3,1,1)
        x = (x - mean) / std
        with torch.no_grad():
            y = self.model(x)  # (1, D) for dinov2_vits14
        feat = y[0].detach().cpu().numpy().astype(np.float32)
        feat /= (np.linalg.norm(feat) + 1e-9)
        return feat

def build_faiss_index(embeddings: np.ndarray) -> "faiss.Index":
    import faiss
    assert embeddings.dtype == np.float32
    d = embeddings.shape[1]
    index = faiss.IndexFlatL2(d)  # exact L2
    index.add(embeddings)
    return index

def knn_distance(index, queries: np.ndarray, k: int = 10) -> np.ndarray:
    # returns mean L2 distance to kNN (excluding self if queries are from the same set is handled by using holdout split)
    import faiss
    D, _ = index.search(queries.astype(np.float32), k)
    # IndexFlatL2 returns squared L2 distances in D
    dist = np.sqrt(np.maximum(D, 0.0))
    return dist.mean(axis=1)

def empirical_cdf(values: np.ndarray):
    # For confidence mapping: conf = 1 - CDF(d)
    v = np.sort(values)
    def cdf(x: float) -> float:
        # fraction <= x
        return float(np.searchsorted(v, x, side="right") / len(v))
    return v, cdf

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", default='/media/niagara/Extreme SSD/sandwichmaking/data/cut_new/subject1_cucumber_c1/1')
    parser.add_argument("--out_dir", default='/home/niagara/detachable-sensors/src/logs')
    parser.add_argument("--extractor", default="dinov2_vits14", choices=["clip_vitb32", "dinov2_vits14"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--calib_frac", type=float, default=0.1)  # holdout fraction for calibration
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths = list_images(args.dataset_dir)
    if len(paths) == 0:
        raise RuntimeError(f"No images found under {args.dataset_dir}")

    # Split for calibration (ID holdout)
    idx = list(range(len(paths)))
    random.shuffle(idx)
    n_cal = max(1, int(len(idx) * args.calib_frac))
    cal_idx = set(idx[:n_cal])
    train_idx = [i for i in idx if i not in cal_idx]

    extractor = FeatureExtractor(args.extractor, args.device)

    # Extract embeddings for ALL images once (train + cal)
    embeddings = []
    kept_paths = []
    for i, p in enumerate(paths):
        img = read_bgr(p)
        if img is None:
            continue
        try:
            feat = extractor(img)
            embeddings.append(feat)
            kept_paths.append(p)
        except Exception as e:
            print(f"[WARN] {p}: {e}")

        if (i + 1) % 200 == 0:
            print(f"Processed {i+1}/{len(paths)}")

    embeddings = np.stack(embeddings, axis=0).astype(np.float32)
    with open(out / "paths.json", "w") as f:
        json.dump(kept_paths, f, indent=2)
    np.save(out / "embeddings.npy", embeddings)

    # Recompute indices after filtering broken images
    # Map original path index → kept index
    path_to_kept = {p: i for i, p in enumerate(kept_paths)}
    kept_train = []
    kept_cal = []
    for i, p in enumerate(paths):
        if p not in path_to_kept:
            continue
        ki = path_to_kept[p]
        if i in cal_idx:
            kept_cal.append(ki)
        else:
            kept_train.append(ki)

    train_emb = embeddings[kept_train]
    cal_emb   = embeddings[kept_cal]

    # Build FAISS on TRAIN only
    index = build_faiss_index(train_emb)
    import faiss
    faiss.write_index(index, str(out / "faiss.index"))

    # Calibration: kNN distance distribution on ID holdout (cal_emb queried against train index)
    cal_d = knn_distance(index, cal_emb, k=args.k)
    sorted_vals = np.sort(cal_d)

    # Choose a default operating point (e.g., 95th percentile distance is “OOD boundary”)
    # i.e. images with larger kNN distance than this are among the farthest 5% of ID.
    p95 = float(np.percentile(cal_d, 95.0))
    p99 = float(np.percentile(cal_d, 99.0))

    calib = {
        "extractor": args.extractor,
        "k": args.k,
        "calib_frac": args.calib_frac,
        "seed": args.seed,
        "knn_dist_sorted": sorted_vals.tolist(),  # for CDF mapping
        "threshold_p95": p95,
        "threshold_p99": p99,
    }
    with open(out / "calib.json", "w") as f:
        json.dump(calib, f, indent=2)

    print("✅ Built index + calibration")
    print(f"  embeddings: {out/'embeddings.npy'} ({embeddings.shape})")
    print(f"  faiss index: {out/'faiss.index'} (train={len(kept_train)})")
    print(f"  calib: {out/'calib.json'} (holdout={len(kept_cal)})")
    print(f"  ID thresholds: p95={p95:.4f}, p99={p99:.4f}")

if __name__ == "__main__":
    main()