FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/huggingface \
    TRANSFORMERS_CACHE=/opt/huggingface

WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install --upgrade pip && \
    python -m pip install --no-cache-dir \
      torch==2.7.0+cpu \
      --extra-index-url https://download.pytorch.org/whl/cpu && \
    grep -v '^torch==' requirements.txt > /tmp/requirements-no-torch.txt && \
    python -m pip install --no-cache-dir -r /tmp/requirements-no-torch.txt && \
    python -m pip install --no-cache-dir --no-deps --force-reinstall \
      torch==2.7.0+cpu \
      --extra-index-url https://download.pytorch.org/whl/cpu

COPY app ./app
COPY data ./data
COPY static ./static

RUN python -c "from sentence_transformers import SentenceTransformer; from transformers import AutoModelForSequenceClassification, AutoTokenizer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); AutoTokenizer.from_pretrained('MoritzLaurer/DeBERTa-v3-base-mnli'); AutoModelForSequenceClassification.from_pretrained('MoritzLaurer/DeBERTa-v3-base-mnli')"

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
