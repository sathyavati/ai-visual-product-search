# AI Visual Product Search for E-commerce
 
Upload a photo of a fashion product to get its category and the most visually similar items from a
44,072-product catalog, or search the catalog in plain English ("black leather wallet").
 
**Live demo:** https://fashion-search.lemonground-8ea624b8.uaenorth.azurecontainerapps.io/ui/
> The demo sleeps when nobody is using it, so the first load can take 1–3 minutes while it starts.
> After that it responds in about a second.
 
![Search by photo](screenshot.jpg)
![Search by text](Screenshot_text.jpg)
 
## What it does
 
- **Classifies** a product photo into 20 categories (top-3 with confidence) and shows a **Grad-CAM**
  heatmap of what the model looked at.
- **Finds similar products** with a fused CNN + CLIP embedding and FAISS similarity search.
- **Handles real-world photos:** a background check routes photos that aren't plain-white catalog shots to a
  CLIP-based classifier, because the CNN trained on catalog images fails on them.
- **Text search:** CLIP's text encoder searches a CLIP image-embedding index.
- **REST API** (FastAPI) alongside the web UI (Gradio).
 
## Results
 
Dataset: [Fashion Product Images (Small)](https://huggingface.co/datasets/ashraq/fashion-product-images-small),
top 20 categories capped at 1,500 images each (22,045 images), stratified 70/15/15 split.
All numbers are on the held-out test set (3,307 images) unless stated.
**Classification**
 
| Model | Params | Test accuracy | Macro-F1 |
|---|---|---|---|
| Simple CNN (from scratch) | 0.4M | 77.0% | 0.780 |
| ResNet50 (fine-tuned) | 23.5M | 94.2% | 0.947 |
| **EfficientNet-B0 (fine-tuned)** | **4.0M** | **95.1%** (top-3 99.8%) | **0.954** |
| CLIP ViT-B/16 frozen + linear probe | 85.8M | 93.2% | 0.937 |
 
**Similar-product search** (each test image as a query)
 
| Embedding | P@5 (same type) | Colour@5 | Type + Colour@5 |
|---|---|---|---|
| EfficientNet only | 0.886 | 0.340 | 0.306 |
| CLIP only | 0.843 | 0.467 | 0.396 |
| **Fused (30% CNN / 70% CLIP)** | **0.893** | 0.435 | **0.392** |
 
The fusion weight was chosen on the validation set. Fusion keeps the CNN's type precision and gets
+28% (relative) more results that match both type and colour than the CNN alone.
 
**Real-world photos** (20 lifestyle photos, 10 categories, collected online, scored once)
 
| Classifier | Top-1 | Top-3 |
|---|---|---|
| EfficientNet only | 7/20 | 12/20 |
| CLIP probe only | 18/20 | 20/20 |
| **Routed (background check + confidence)** | **18/20** | **20/20** |
 
On the catalog test set the router keeps accuracy at 95.3%, since 96% of catalog images stay on EfficientNet.
This is a small sample, so treat it as an indication rather than a benchmark.
 
**Text search** (225 colour + type queries generated automatically from catalog labels, e.g. "black watches")
 
| Metric | @10 |
|---|---|
| Results matching the queried type | 0.751 |
| Results matching the queried colour | 0.591 |
| Results matching type **and** colour | 0.439 |
| Exact product found from its full name (1,000 names, 44,072 products) | 0.150 |
 
**Inference on CPU** (EfficientNet-B0, mean of 100 runs at batch size 1, 2-core Colab CPU, all rows measured in the same session)
 
| Format | Size | Latency | Test accuracy |
|---|---|---|---|
| PyTorch FP32 | 16.4 MB | 121.0 ms | 95.07% |
| **ONNX FP32 (deployed)** | 16.1 MB | 16.1 ms | 95.07% |
| ONNX INT8 (static, QDQ) | 4.8 MB | 27.8 ms | 92.68% |
 
Timings vary between Colab sessions (in an earlier session: PyTorch 43.7 ms vs ONNX 17–18 ms), but ONNX FP32 was
at least 2.5× faster than PyTorch in every run. INT8 was slower than FP32 on this CPU (no VNNI instructions)
and lost accuracy, so FP32 ONNX is deployed.
 
## Architecture
 
```
photo ─► background + confidence check ─┬─► EfficientNet-B0 (ONNX) ─► category + Grad-CAM
                                         └─► CLIP + linear probe     ─► category
photo ─► [EfficientNet emb ; CLIP emb] ─► FAISS (cosine) ─► similar products
text  ─► CLIP text encoder ─► FAISS over CLIP image embeddings ─► matching products
```
 
## Deployment
 
- Docker image built by **GitHub Actions** on every push (`.github/workflows/docker.yml`) and pushed to
  GitHub Container Registry.
- Model weights and catalog embeddings (~200 MB) are downloaded from a Hugging Face model repo at build time.
- Runs on **Azure Container Apps** (2 vCPU, 4 GB RAM, scales to zero when idle).
 
Run it locally:
 
```bash
docker build --build-arg ARTIFACTS_REPO=HF_USERNAME/fashion-search-artifacts -t fashion-search .
docker run -p 7860:7860 fashion-search   # then open http://localhost:7860
```
 
## API
 
| Method | Path | Description |
|---|---|---|
| GET | `/health` | Status and catalog size |
| POST | `/classify?mode=auto` | Image file → top-3 categories and which model answered |
| POST | `/search/image?k=5` | Image file → similar products |
| GET | `/search/text?q=red+kurta&k=5` | Text → matching products |
| GET | `/image/{row}` | Catalog product image |
| GET | `/docs` | Interactive API docs |
 
```bash
curl -X POST -F "file=@shoe.jpg" "[https://fashion-search.lemonground-8ea624b8.uaenorth.azurecontainerapps.io/ui/]"
```
 
## Files
 
- `training_and_evaluation.ipynb`: training, evaluation, fusion, real-world test, ONNX export and benchmark,
  then INT8 quantisation, text-search evaluation and deployment artifacts (Google Colab)
- `app.py`: FastAPI + Gradio app
- `core.py`: search engine (ONNX Runtime, FAISS, routing)
- `models.py`: CLIP and Grad-CAM loading
- `Dockerfile`, `.github/workflows/docker.yml`: build and CI
 
