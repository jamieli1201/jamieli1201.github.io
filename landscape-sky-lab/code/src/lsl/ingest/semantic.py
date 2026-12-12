"""Multilingual (English/Chinese) local semantic search over catalog previews and keyframes."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from lsl.hardware import detect_compute

# Bilingual visual concept lexicon mapping EN + ZH queries to interpretable visual feature weights:
# Feature indices (128-D fallback vector):
#   0..47:   4x4 grid mean RGB (48)
#   48..63:  4x4 grid edge energy (16)
#   64..79:  16-bin Hue histogram (16)
#   80..95:  16-bin Brightness histogram (16)
#   96..103: Global stats: [sky_blue_top, warm_sunset_top, snow_bright_high, green_foliage,
#                           dark_night, star_point_density, water_horiz_sym, contrast_std]
_CONCEPT_PROFILES: list[tuple[tuple[str, ...], dict[int, float]]] = [
    (("night", "milky way", "stars", "astro", "starry", "银河", "星空", "星轨", "夜晚", "夜空"),
     {98: -1.2, 100: 2.5, 101: 2.8, 80: 1.5, 81: 1.2}),
    (("snow", "glacier", "ice", "peak", "alpine", "tibet", "mountain", "雪山", "冰川", "山峰", "高原", "西藏"),
     {98: 2.4, 100: -1.0, 103: 1.1, 48: 0.9, 49: 0.9}),
    (("sunset", "sunrise", "golden hour", "alpenglow", "dusk", "dawn", "日落", "日出", "晚霞", "朝霞", "金山", "日照金山"),
     {97: 2.8, 64: 1.8, 65: 1.5, 96: -0.5, 100: -0.3}),
    (("blue sky", "clear sky", "daylight", "蓝天", "晴天", "白天"),
     {96: 2.5, 73: 1.5, 74: 1.5, 100: -1.5}),
    (("lake", "water", "river", "reflection", "ocean", "waves", "湖", "水", "倒影", "海", "河流"),
     {102: 2.4, 96: 0.8, 72: 1.0, 73: 1.0}),
    (("forest", "tree", "grass", "meadow", "green", "森林", "树", "草地", "草原", "绿色"),
     {99: 2.6, 68: 1.4, 69: 1.4, 70: 1.2}),
    (("dark", "silhouette", "shadow", "剪影", "暗调", "黑夜"),
     {100: 2.2, 80: 1.6, 103: 0.6}),
]


def _extract_fallback_descriptor(img_rgb: np.ndarray) -> np.ndarray:
    """Compute a normalized 128-D interpretable color/structure/astro visual vector."""
    vec = np.zeros(128, dtype=np.float32)
    small = cv2.resize(img_rgb, (128, 96), interpolation=cv2.INTER_AREA)
    f = small.astype(np.float32) / 255.0

    # 4x4 spatial RGB (0..47) + edge energy (48..63)
    gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.sqrt(gx * gx + gy * gy)
    for r in range(4):
        for c in range(4):
            y0, y1 = r * 24, (r + 1) * 24
            x0, x1 = c * 32, (c + 1) * 32
            idx = r * 4 + c
            vec[idx * 3 : idx * 3 + 3] = np.mean(f[y0:y1, x0:x1], axis=(0, 1))
            vec[48 + idx] = float(np.mean(edge[y0:y1, x0:x1])) * 3.0

    hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
    hue = hsv[..., 0] / 360.0
    sat = hsv[..., 1]
    val = hsv[..., 2]
    h_hist, _ = np.histogram(hue[sat > 0.15], bins=16, range=(0.0, 1.0))
    if np.sum(h_hist) > 0:
        vec[64:80] = h_hist.astype(np.float32) / float(np.sum(h_hist))
    v_hist, _ = np.histogram(val, bins=16, range=(0.0, 1.0))
    vec[80:96] = v_hist.astype(np.float32) / max(1.0, float(np.sum(v_hist)))

    # Semantic summary indicators (96..103)
    top_hue = hue[:40, :]
    top_sat = sat[:40, :]
    top_val = val[:40, :]
    vec[96] = float(np.mean((top_hue > 0.50) & (top_hue < 0.72) & (top_sat > 0.20) & (top_val > 0.35)))
    vec[97] = float(np.mean(((top_hue < 0.14) | (top_hue > 0.88)) & (top_sat > 0.25) & (top_val > 0.30)))
    vec[98] = float(np.mean((val > 0.75) & (sat < 0.20)))
    vec[99] = float(np.mean((hue > 0.22) & (hue < 0.44) & (sat > 0.20)))
    vec[100] = float(np.mean(val < 0.18))
    # Star-point proxy: isolated bright dots over dark neighborhood
    blur_bg = cv2.GaussianBlur(gray, (0, 0), 2.5)
    star_pts = float(np.mean((gray - blur_bg > 0.12) & (blur_bg < 0.20))) * 40.0
    vec[101] = min(1.0, star_pts)
    # Reflection proxy: top-bottom mirror correlation in lower/upper bands
    top_b = gray[16:48, :]
    bot_b = np.flipud(gray[48:80, :])
    vec[102] = max(0.0, float(np.corrcoef(top_b.ravel(), bot_b.ravel())[0, 1])) if np.std(top_b) > 1e-4 and np.std(bot_b) > 1e-4 else 0.0
    vec[103] = float(np.std(gray)) * 2.5

    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-8 else vec


def _encode_fallback_query(query: str) -> np.ndarray:
    q = query.lower().strip()
    vec = np.zeros(128, dtype=np.float32)
    matched = False
    for keywords, weights in _CONCEPT_PROFILES:
        if any(kw in q for kw in keywords):
            matched = True
            for idx, w in weights.items():
                vec[idx] += w
    if not matched:
        # Neutral balanced vector so metadata lexical matching dominates when query is camera/place text
        vec[103] = 0.5
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-8 else vec


class SemanticIndex:
    """Unified CLIP/SigLIP (CUDA/MPS/CPU) semantic index with transparent bilingual offline fallback."""

    def __init__(self, prefer_device: str = "auto", model_name: str = "xlm-roberta-base-ViT-B-32") -> None:
        caps = detect_compute(prefer_device=prefer_device)
        self.device = caps.torch_device
        self.model_name = model_name
        self.backend = "offline_descriptor_fallback"
        self._clip_model = None
        self._clip_preprocess = None
        self._clip_tokenizer = None

        try:
            import open_clip  # type: ignore
            import torch  # type: ignore

            # Only load locally cached model without unexpected offline failures
            model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained="laion5b_s13b_b90k")
            model = model.to(self.device).eval()
            self._clip_model = model
            self._clip_preprocess = preprocess
            self._clip_tokenizer = open_clip.get_tokenizer(model_name)
            self._torch = torch
            self.backend = "open_clip"
        except Exception:
            self.backend = "offline_descriptor_fallback"

    def encode_image(self, image_path: Path) -> np.ndarray:
        im = Image.open(image_path).convert("RGB")
        if self.backend == "open_clip" and self._clip_model is not None:
            with self._torch.no_grad():
                t = self._clip_preprocess(im).unsqueeze(0).to(self.device)
                feat = self._clip_model.encode_image(t)
                feat = feat / feat.norm(dim=-1, keepdim=True)
                return feat.squeeze(0).cpu().numpy().astype(np.float32)
        return _extract_fallback_descriptor(np.asarray(im))

    def encode_text(self, query: str) -> np.ndarray:
        if self.backend == "open_clip" and self._clip_model is not None:
            with self._torch.no_grad():
                tok = self._clip_tokenizer([query]).to(self.device)
                feat = self._clip_model.encode_text(tok)
                feat = feat / feat.norm(dim=-1, keepdim=True)
                return feat.squeeze(0).cpu().numpy().astype(np.float32)
        return _encode_fallback_query(query)

    def index_catalog(self, catalog: Any) -> dict[str, Any]:
        assets = catalog.query_assets()
        count = 0
        with sqlite3.connect(catalog.db_path) as conn:
            for a in assets:
                target = Path(a["preview_path"]) if a.get("preview_path") and Path(a["preview_path"]).exists() else Path(a["path"])
                if not target.exists():
                    continue
                vec = self.encode_image(target)
                conn.execute(
                    "INSERT OR REPLACE INTO embeddings(asset_id, backend, model_id, dim, vector) VALUES (?, ?, ?, ?, ?)",
                    (a["asset_id"], self.backend, self.model_name if self.backend == "open_clip" else "bilingual_descriptor_128d", len(vec), vec.tobytes()),
                )
                count += 1
        return {"indexed": count, "backend": self.backend, "device": self.device}

    def search(self, catalog: Any, query: str, top_k: int = 20) -> dict[str, Any]:
        q_vec = self.encode_text(query)
        q_lower = query.lower().strip()
        assets = {a["asset_id"]: a for a in catalog.query_assets()}
        scored: list[dict[str, Any]] = []

        with sqlite3.connect(catalog.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM embeddings").fetchall()
            if not rows:
                self.index_catalog(catalog)
                rows = conn.execute("SELECT * FROM embeddings").fetchall()

            for r in rows:
                aid = r["asset_id"]
                asset = assets.get(aid)
                if asset is None:
                    continue
                v = np.frombuffer(r["vector"], dtype=np.float32)
                if len(v) != len(q_vec):
                    continue
                sim = float(np.dot(v, q_vec))
                # Slight metadata lexical match boost when query mentions lens/model/filename/sequence
                hay = f"{asset.get('file_name','')} {asset.get('model','')} {asset.get('lens_model','')} {asset.get('sequence_type','')}".lower()
                if q_lower and q_lower in hay:
                    sim += 0.35
                scored.append({
                    "asset_id": aid,
                    "file_name": asset["file_name"],
                    "path": asset["path"],
                    "preview_path": asset.get("preview_path"),
                    "sequence_type": asset.get("sequence_type"),
                    "score": round(sim, 4),
                    "backend": r["backend"],
                })

        scored.sort(key=lambda d: d["score"], reverse=True)
        return {
            "query": query,
            "backend": self.backend,
            "device": self.device,
            "note": (
                "Full neural multilingual CLIP active"
                if self.backend == "open_clip"
                else "Using offline 128-D visual descriptor + EN/ZH concept fallback (install lsl[ml] for full CLIP/SigLIP)"
            ),
            "results": scored[:top_k],
        }
