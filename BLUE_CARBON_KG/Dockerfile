FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    USE_TF=0 \
    TRANSFORMERS_NO_TF=1 \
    LITELLM_LOCAL_MODEL_COST_MAP=True

WORKDIR /app

# System dependencies for PyMuPDF / optional Tesseract OCR / Java (HermiT)
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    default-jre-headless \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENTRYPOINT ["python", "main.py"]
CMD ["--help"]
