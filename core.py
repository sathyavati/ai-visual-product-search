"""Search engine: ONNX classifier, background-based routing, fused image search and CLIP text search.

This module needs no PyTorch. CLIP, Grad-CAM and the catalog images are passed in by models.py.
"""
import json
import os

import faiss
import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image

ART_DIR = os.environ.get("ART_DIR", "artifacts")
FUSION_W = float(os.environ.get("FUSION_W", "0.3"))   # chosen on validation data
CONF_THRESHOLD = 0.5                                   # EfficientNet confidence below this -> CLIP
WHITE_BORDER_CUTOFF = 0.5                              # fraction of near-white border pixels for a catalog photo

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def preprocess(img: Image.Image) -> np.ndarray:
    """Same as the training eval transform: resize 224x224, scale to [0, 1], ImageNet normalisation."""
    img = img.convert("RGB").resize((224, 224), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((x - _MEAN) / _STD)[None].astype(np.float32)


def border_white_fraction(img: Image.Image, frac: float = 0.08, thr: int = 225) -> float:
    """Fraction of pixels in an 8% border band whose RGB values all exceed `thr`."""
    a = np.asarray(img.convert("RGB").resize((224, 224)))
    b = int(224 * frac)
    border = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3),
                             a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    return float((border.min(axis=1) > thr).mean())


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class Engine:
    """Loads the exported artifacts and answers classify / image-search / text-search requests.

    clip_image(pil) -> (512,) and clip_text(list[str]) -> (n, 512) return L2-normalised CLIP embeddings.
    gradcam(x) -> (224, 224) heatmap in [0, 1], or None if unavailable.
    get_image(row) -> PIL image of catalog item `row`, or None if unavailable.
    """

    MODES = ("auto", "efficientnet", "clip")

    def __init__(self, clip_image, clip_text, gradcam=None, get_image=None, art_dir: str = ART_DIR):
        self.clip_image, self.clip_text = clip_image, clip_text
        self.gradcam, self.get_image = gradcam, get_image

        self.classes = json.load(open(os.path.join(art_dir, "classes.json")))
        self.catalog = pd.read_parquet(os.path.join(art_dir, "catalog.parquet"))
        self.session = ort.InferenceSession(os.path.join(art_dir, "effnet.onnx"),
                                            providers=["CPUExecutionProvider"])
        self.probe_W = np.load(os.path.join(art_dir, "probe_W.npy")).astype(np.float32)
        self.probe_b = np.load(os.path.join(art_dir, "probe_b.npy")).astype(np.float32)

        eff = l2norm(np.load(os.path.join(art_dir, "eff_embs.npy")).astype(np.float32))
        clip = l2norm(np.load(os.path.join(art_dir, "clip_embs.npy")).astype(np.float32))
        if not (len(eff) == len(clip) == len(self.catalog)):
            raise ValueError(f"Row counts differ: eff {len(eff)}, clip {len(clip)}, catalog {len(self.catalog)}")

        fused = np.hstack([np.sqrt(FUSION_W) * eff, np.sqrt(1 - FUSION_W) * clip]).astype(np.float32)
        self.fused_index = faiss.IndexFlatIP(fused.shape[1])
        self.fused_index.add(np.ascontiguousarray(fused))
        self.text_index = faiss.IndexFlatIP(clip.shape[1])
        self.text_index.add(np.ascontiguousarray(clip))
        del eff, fused

    # ----------------------------------------------------------------- internals
    def _analyze(self, img: Image.Image) -> dict:
        x = preprocess(img)
        logits, emb = self.session.run(["logits", "embedding"], {"image": x})
        return {"x": x,
                "eff_probs": softmax(logits[0]),
                "eff_emb": l2norm(emb[0]),
                "clip_emb": np.asarray(self.clip_image(img), dtype=np.float32).reshape(-1),
                "white": border_white_fraction(img)}

    def _route(self, a: dict, mode: str):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        catalog = a["white"] >= WHITE_BORDER_CUTOFF
        unsure = float(a["eff_probs"].max()) < CONF_THRESHOLD
        if mode == "clip":
            return "clip", "CLIP selected"
        if mode == "efficientnet":
            return "efficientnet", "EfficientNet selected"
        if not catalog:
            return "clip", "real-world photo (background is not plain white)"
        if unsure:
            return "clip", f"EfficientNet unsure ({float(a['eff_probs'].max()):.0%} < {CONF_THRESHOLD:.0%})"
        return "efficientnet", "catalog-style photo"

    def _results(self, scores, ids, exclude_self: bool = False) -> list:
        out = []
        for s, i in zip(scores, ids):
            if i < 0 or (exclude_self and s > 0.999):
                continue
            r = self.catalog.iloc[int(i)]
            out.append({"row": int(i), "id": int(r["id"]), "name": r["productDisplayName"],
                        "type": r["articleType"], "colour": r["baseColour"], "score": round(float(s), 4)})
        return out

    # ----------------------------------------------------------------- public API
    def classify(self, img: Image.Image, mode: str = "auto", top_k: int = 3, analysis: dict = None) -> dict:
        a = analysis or self._analyze(img)
        model, reason = self._route(a, mode)
        if model == "clip":
            probs = softmax(a["clip_emb"] @ self.probe_W.T + self.probe_b)
        else:
            probs = a["eff_probs"]
        top = np.argsort(probs)[::-1][:top_k]
        return {"model": model, "reason": reason,
                "white_border_fraction": round(a["white"], 3),
                "predictions": [{"category": self.classes[i], "probability": round(float(probs[i]), 4)}
                                for i in top]}

    def search_image(self, img: Image.Image, k: int = 5, analysis: dict = None) -> list:
        a = analysis or self._analyze(img)
        q = np.hstack([np.sqrt(FUSION_W) * a["eff_emb"], np.sqrt(1 - FUSION_W) * a["clip_emb"]])
        scores, ids = self.fused_index.search(q[None].astype(np.float32), k + 1)
        return self._results(scores[0], ids[0], exclude_self=True)[:k]

    def search_text(self, query: str, k: int = 5) -> list:
        q = np.asarray(self.clip_text([query]), dtype=np.float32).reshape(1, -1)
        scores, ids = self.text_index.search(l2norm(q), k)
        return self._results(scores[0], ids[0])

    def analyze_and_search(self, img: Image.Image, mode: str = "auto", k: int = 5) -> dict:
        """One pass over the image: category, routing decision, similar products and (if available) Grad-CAM."""
        a = self._analyze(img)
        result = self.classify(img, mode, analysis=a)
        result["similar"] = self.search_image(img, k, analysis=a)
        result["gradcam"] = None
        if result["model"] == "efficientnet" and self.gradcam is not None:
            result["gradcam"] = self.gradcam(a["x"])
        return result
