"""PyTorch parts: CLIP encoders, Grad-CAM on EfficientNet-B0, and catalog images from the Hugging Face dataset."""
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models as tvm
from transformers import CLIPModel, CLIPProcessor

ART_DIR = os.environ.get("ART_DIR", "artifacts")
CLIP_NAME = "openai/clip-vit-base-patch16"
DATASET = "ashraq/fashion-product-images-small"

torch.set_num_threads(max(1, os.cpu_count() or 1))


def _features(o):
    # transformers may return a tensor or a model output, depending on version
    return o if torch.is_tensor(o) else o.pooler_output


class Clip:
    def __init__(self):
        self.model = CLIPModel.from_pretrained(CLIP_NAME).eval()
        self.proc = CLIPProcessor.from_pretrained(CLIP_NAME)

    @torch.no_grad()
    def image(self, img: Image.Image) -> np.ndarray:
        inp = self.proc(images=[img.convert("RGB")], return_tensors="pt")
        o = _features(self.model.get_image_features(**inp))
        return F.normalize(o, dim=-1)[0].numpy()

    @torch.no_grad()
    def text(self, texts) -> np.ndarray:
        inp = self.proc(text=list(texts), return_tensors="pt", padding=True, truncation=True)
        o = _features(self.model.get_text_features(**inp))
        return F.normalize(o, dim=-1).numpy()


class GradCAM:
    """Grad-CAM on the last feature block of the fine-tuned EfficientNet-B0 (PyTorch weights)."""

    def __init__(self, n_classes: int):
        m = tvm.efficientnet_b0(weights=None)
        m.classifier[1] = torch.nn.Linear(m.classifier[1].in_features, n_classes)
        m.load_state_dict(torch.load(os.path.join(ART_DIR, "efficientnet_b0.pt"), map_location="cpu"))
        self.model = m.eval()
        self.acts = self.grads = None

        def fwd_hook(mod, inp, out):          # same approach as the training notebook
            self.acts = out
            if out.requires_grad:
                out.register_hook(lambda g: setattr(self, "grads", g))

        self.model.features[-1].register_forward_hook(fwd_hook)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        with torch.enable_grad():
            t = torch.from_numpy(x).requires_grad_(True)
            out = self.model(t)
            self.model.zero_grad()
            out[0, out.argmax(1).item()].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].detach()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.numpy()


def load_all(n_classes: int = 20) -> dict:
    from datasets import load_dataset

    clip = Clip()
    ds = load_dataset(DATASET, split="train")

    def get_image(row: int):
        return ds[int(row)]["image"].convert("RGB")

    return {"clip_image": clip.image, "clip_text": clip.text,
            "gradcam": GradCAM(n_classes), "get_image": get_image}
