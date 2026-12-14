"""FastAPI service + Gradio UI for AI Visual Product Search.

API:
  GET  /health                 status and catalog size
  POST /classify               image file -> category (top-3), routing decision
  POST /search/image           image file -> similar catalog products (fused EfficientNet + CLIP)
  GET  /search/text?q=...      text -> matching catalog products (CLIP text encoder)
  GET  /image/{row}            catalog product image (JPEG)
  GET  /docs                   interactive API docs
UI:  /ui
"""
import io
import time

import gradio as gr
import matplotlib
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import RedirectResponse, Response
from PIL import Image, UnidentifiedImageError

import core
import models

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
_t0 = time.time()
engine = core.Engine(**models.load_all())
LOAD_SECONDS = round(time.time() - _t0, 1)

app = FastAPI(title="AI Visual Product Search", version="1.0.0",
              description="Classify fashion product photos and find visually similar products, "
                          "or search the catalog by text.")


async def _read_image(file: UploadFile) -> Image.Image:
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image larger than 10 MB")
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "File is not a readable image (use JPG, PNG or WEBP)")


def _mode(mode: str) -> str:
    mode = mode.lower()
    if mode not in core.Engine.MODES:
        raise HTTPException(422, f"mode must be one of {core.Engine.MODES}")
    return mode


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/ui")


@app.get("/health")
def health():
    return {"status": "ok", "catalog_size": len(engine.catalog), "classes": len(engine.classes),
            "fusion_w": core.FUSION_W, "startup_seconds": LOAD_SECONDS}


@app.post("/classify")
async def classify(file: UploadFile = File(...), mode: str = Query("auto")):
    img = await _read_image(file)
    t = time.perf_counter()
    out = engine.classify(img, _mode(mode))
    out["latency_ms"] = round((time.perf_counter() - t) * 1000, 1)
    return out


@app.post("/search/image")
async def search_image(file: UploadFile = File(...), k: int = Query(5, ge=1, le=50)):
    img = await _read_image(file)
    t = time.perf_counter()
    results = engine.search_image(img, k)
    return {"k": k, "latency_ms": round((time.perf_counter() - t) * 1000, 1), "results": results}


@app.get("/search/text")
def search_text(q: str = Query(..., min_length=1, max_length=200), k: int = Query(5, ge=1, le=50)):
    t = time.perf_counter()
    results = engine.search_text(q, k)
    return {"query": q, "k": k, "latency_ms": round((time.perf_counter() - t) * 1000, 1), "results": results}


@app.get("/image/{row}")
def catalog_image(row: int):
    if not 0 <= row < len(engine.catalog):
        raise HTTPException(404, "No such catalog row")
    img = engine.get_image(row) if engine.get_image else None
    if img is None:
        raise HTTPException(404, "Catalog images are not available")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return Response(buf.getvalue(), media_type="image/jpeg")


# ------------------------------------------------------------------------- Gradio UI
_JET = matplotlib.colormaps["jet"]
UI_MODES = {"Auto": "auto", "EfficientNet (catalog photos)": "efficientnet", "CLIP (any photo)": "clip"}


def _gallery(results):
    items = []
    for r in results:
        img = engine.get_image(r["row"]) if engine.get_image else None
        if img is not None:
            items.append((img, f"{r['name'][:40]} ({r['score']:.2f})"))
    return items


def ui_photo(img, mode_label):
    if img is None:
        return None, None, [], ""
    out = engine.analyze_and_search(img.convert("RGB"), UI_MODES[mode_label])
    label = {p["category"]: p["probability"] for p in out["predictions"]}
    overlay = None
    if out["gradcam"] is not None:
        base = np.asarray(img.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
        heat = _JET(out["gradcam"])[..., :3]
        overlay = Image.fromarray((np.clip(0.55 * base + 0.45 * heat, 0, 1) * 255).astype("uint8"))
    model_name = "EfficientNet-B0 (ONNX)" if out["model"] == "efficientnet" else "CLIP + linear probe"
    note = f"**Category model:** {model_name}. {out['reason'].capitalize()}.  \n**Similar products:** fused EfficientNet + CLIP search."
    if out["model"] == "clip":
        note += "  \nGrad-CAM is only shown for EfficientNet."
    return label, overlay, _gallery(out["similar"]), note


def ui_text(q):
    if not q or not q.strip():
        return []
    return _gallery(engine.search_text(q.strip(), 10))


with gr.Blocks(title="AI Visual Product Search") as demo:
    gr.Markdown("# AI Visual Product Search\nFind a product's category and visually similar items "
                f"in a {len(engine.catalog):,}-product fashion catalog, by photo or by text. "
                "API docs: [/docs](/docs)")
    with gr.Tab("Search by photo"):
        with gr.Row():
            inp = gr.Image(type="pil", label="Product photo", height=320)
            with gr.Column():
                mode = gr.Radio(list(UI_MODES), value="Auto", label="Category model")
                out_label = gr.Label(num_top_classes=3, label="Predicted category")
                out_cam = gr.Image(label="Grad-CAM: where the model looked", height=220)
        btn = gr.Button("Search", variant="primary")
        out_note = gr.Markdown()
        out_gal = gr.Gallery(label="Similar products", columns=5, height="auto")
        btn.click(ui_photo, [inp, mode], [out_label, out_cam, out_gal, out_note])
    with gr.Tab("Search by text"):
        txt = gr.Textbox(label="Describe what you're looking for", placeholder="e.g. red floral kurta")
        txt_btn = gr.Button("Search", variant="primary")
        txt_gal = gr.Gallery(label="Matching products", columns=5, height="auto")
        gr.Examples(["black leather wallet", "red floral kurta", "white sports shoes",
                     "brown leather belt", "blue denim jeans"], inputs=txt)
        txt_btn.click(ui_text, txt, txt_gal)
        txt.submit(ui_text, txt, txt_gal)

app = gr.mount_gradio_app(app, demo, path="/ui")
