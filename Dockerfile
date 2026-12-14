FROM python:3.12-slim

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt \
 && chown user /app

USER user
ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    GRADIO_ANALYTICS_ENABLED=False \
    ART_DIR=/app/artifacts

# Download CLIP and the catalog images at build time, so the app starts quickly
RUN python -c "from transformers import CLIPModel, CLIPProcessor; \
CLIPModel.from_pretrained('openai/clip-vit-base-patch16'); \
CLIPProcessor.from_pretrained('openai/clip-vit-base-patch16'); \
from datasets import load_dataset; load_dataset('ashraq/fashion-product-images-small', split='train')"

# Model weights, ONNX model and catalog embeddings (~200 MB) live in a Hugging Face model repo
ARG ARTIFACTS_REPO
RUN test -n "$ARTIFACTS_REPO" || (echo "Pass --build-arg ARTIFACTS_REPO=<user>/<repo>" && exit 1)
RUN python -c "from huggingface_hub import snapshot_download; \
snapshot_download(repo_id='${ARTIFACTS_REPO}', local_dir='/app/artifacts')"

COPY --chown=user . /app

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
