---
title: AI Visual Product Search
emoji: 🛍️
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# AI Visual Product Search

Upload a fashion product photo to get its category and the most visually similar products from a
44,072-item catalog, or search the catalog by text ("black leather wallet").

## How it works

- **Classifier:** EfficientNet-B0 fine-tuned on 20 product categories (95.1% test accuracy), exported to
  ONNX for fast CPU inference.
- **Routing:** photos without a plain white background (real-world photos), or where EfficientNet is
  less than 50% confident, are classified by a frozen CLIP ViT-B/16 with a linear probe instead.
- **Similar products:** fused embedding search, 30% EfficientNet + 70% CLIP features, with FAISS.
- **Text search:** CLIP's text encoder over the same CLIP image embeddings.
- **Explainability:** Grad-CAM heatmap for EfficientNet predictions.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Status and catalog size |
| POST | `/classify?mode=auto` | Image file → top-3 categories and which model answered |
| POST | `/search/image?k=5` | Image file → similar products |
| GET | `/search/text?q=red+kurta&k=5` | Text → matching products |
| GET | `/image/{row}` | Catalog product image |
| GET | `/docs` | Interactive API docs |

Example:

```bash
curl -X POST -F "file=@shoe.jpg" "https://<your-space>.hf.space/search/image?k=5"
```

Dataset: [Fashion Product Images (Small)](https://huggingface.co/datasets/ashraq/fashion-product-images-small).
