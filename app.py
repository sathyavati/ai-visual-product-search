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
            items.append((img, r["name"]))
    return items


def ui_photo(img, mode_label):
    if img is None:
        return None, gr.update(value=None, visible=False), [], ""
    out = engine.analyze_and_search(img.convert("RGB"), UI_MODES[mode_label])
    label = {p["category"]: p["probability"] for p in out["predictions"]}
    overlay = None
    if out["gradcam"] is not None:
        base = np.asarray(img.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
        heat = _JET(out["gradcam"])[..., :3]
        overlay = Image.fromarray((np.clip(0.55 * base + 0.45 * heat, 0, 1) * 255).astype("uint8"))
    model_name = "EfficientNet-B0 (ONNX)" if out["model"] == "efficientnet" else "CLIP + linear probe"
    note = f"**Category model:** {model_name}. {out['reason'][0].upper() + out['reason'][1:]}.  \n**Similar products:** fused EfficientNet + CLIP search."
    if out["model"] == "clip":
        note += "  \nGrad-CAM is only shown for EfficientNet."
    cam = gr.update(value=overlay, visible=overlay is not None)
    return label, cam, _gallery(out["similar"]), note


def ui_text(q):
    if not q or not q.strip():
        return []
    return _gallery(engine.search_text(q.strip(), 10))


THEME = gr.themes.Base(
    primary_hue="blue",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_lg,
).set(
    body_background_fill="#f5f6f8",
    body_text_color="#111827",
    block_background_fill="#ffffff",
    block_border_width="0px",
    block_shadow="0 1px 2px rgba(16,24,40,.06), 0 1px 3px rgba(16,24,40,.10)",
    block_label_background_fill="#ffffff",
    block_label_text_color="#6b7280",
    block_title_text_weight="600",
    button_primary_background_fill="#1d4ed8",
    button_primary_background_fill_hover="#1e40af",
    button_primary_text_color="#ffffff",
    button_large_radius="10px",
    input_background_fill="#ffffff",
    input_border_color="#e5e7eb",
)

CSS = """
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; }
#shop-header { display: flex; align-items: center; justify-content: space-between;
  padding: 14px 4px 10px; border-bottom: 1px solid #e5e7eb; margin-bottom: 6px; }
#shop-header .brand { font-size: 20px; font-weight: 800; letter-spacing: -0.02em; color: #111827; }
#shop-header .brand span { color: #1d4ed8; }
#shop-header .links a { color: #374151; text-decoration: none; font-size: 14px; margin-left: 18px; }
#shop-header .links a:hover { color: #1d4ed8; }
#hero { padding: 22px 4px 8px; }
#hero h1 { font-size: 34px; line-height: 1.15; font-weight: 800; letter-spacing: -0.03em; margin: 0 0 8px; }
#hero p { color: #4b5563; font-size: 16px; margin: 0 0 14px; max-width: 640px; }
#hero .chips span { display: inline-block; background: #eef2ff; color: #1e3a8a; border-radius: 999px;
  padding: 5px 12px; font-size: 13px; font-weight: 500; margin: 0 8px 8px 0; }
.section-title h3 { font-size: 18px; font-weight: 700; margin: 18px 0 2px; }
.card { background: #ffffff; border-radius: 14px; padding: 14px !important;
  box-shadow: 0 1px 2px rgba(16,24,40,.06), 0 1px 3px rgba(16,24,40,.10); }
.results .caption-label { font-size: 12px !important; }
.note { color: #4b5563; font-size: 14px; }
#footer { color: #6b7280; font-size: 13px; border-top: 1px solid #e5e7eb; margin-top: 24px; padding-top: 12px; }
"""

HEADER = """
<div id="shop-header">
  <div class="brand">Visual<span>Search</span></div>
  <div class="links"><a href="#search">Shop by photo</a><a href="/docs" target="_blank">API</a></div>
</div>
<div id="hero">
  <h1>See it. Snap it. Find it.</h1>
  <p>Upload a photo of any fashion item to see what it is and shop similar products,
  or describe what you want in plain words.</p>
  <div class="chips"><span>{n:,} products</span><span>20 categories</span>
  <span>Photo or text search</span><span>Grad-CAM heatmaps</span></div>
</div>
"""

FOOTER = """
<div id="footer">How it works: an EfficientNet-B0 classifier (ONNX) handles catalog-style photos, and a CLIP model
handles real-world photos. Similar products come from a fused EfficientNet + CLIP embedding searched with FAISS,
and text search uses CLIP's text encoder. API documentation: <a href="/docs">/docs</a>.</div>
"""

with gr.Blocks(title="AI Visual Product Search") as demo:
    gr.HTML(HEADER.replace("{n:,}", f"{len(engine.catalog):,}"))
    with gr.Tab("Shop by photo", elem_id="search"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_classes="card"):
                inp = gr.Image(type="pil", label="Your photo", height=330)
                btn = gr.Button("Find similar products", variant="primary", size="lg")
                with gr.Accordion("Model settings", open=False):
                    mode = gr.Radio(list(UI_MODES), value="Auto", label="Category model",
                                    info="Auto picks the best model for your photo")
            with gr.Column(scale=4, elem_classes="card"):
                out_label = gr.Label(num_top_classes=3, label="Detected category")
                out_cam = gr.Image(label="Why: where the model looked (Grad-CAM)", height=210, visible=False)
                out_note = gr.Markdown(elem_classes="note")
        gr.Markdown("### Similar products", elem_classes="section-title")
        out_gal = gr.Gallery(show_label=False, columns=5, height=270, object_fit="contain",
                             elem_classes="results")
        btn.click(ui_photo, [inp, mode], [out_label, out_cam, out_gal, out_note])
    with gr.Tab("Shop by description"):
        with gr.Row(equal_height=True):
            txt = gr.Textbox(show_label=False, placeholder="Search for products, e.g. red floral kurta",
                             scale=6, container=False)
            txt_btn = gr.Button("Search", variant="primary", scale=1)
        gr.Examples(["black leather wallet", "red floral kurta", "white sports shoes",
                     "brown leather belt", "blue denim jeans"], inputs=txt, label="Popular searches")
        gr.Markdown("### Results", elem_classes="section-title")
        txt_gal = gr.Gallery(show_label=False, columns=5, height=480, object_fit="contain",
                             elem_classes="results")
        txt_btn.click(ui_text, txt, txt_gal)
        txt.submit(ui_text, txt, txt_gal)
    gr.HTML(FOOTER)

app = gr.mount_gradio_app(app, demo, path="/ui", theme=THEME, css=CSS)
