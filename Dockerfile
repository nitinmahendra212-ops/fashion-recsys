FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    RECSYS_ARTIFACTS=/app/models/serving

# libgomp is needed by LightGBM and FAISS
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU wheels keep the image around 2 GB instead of pulling CUDA
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt requirements-vision.txt ./
RUN pip install -r requirements.txt -r requirements-vision.txt

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-deps .

# artifacts from scripts/build_serving.py are mounted at runtime:
#   docker run -p 8000:8000 -v $PWD/models/serving:/app/models/serving fashion-recsys
EXPOSE 8000
CMD ["uvicorn", "recsys.api:app", "--host", "0.0.0.0", "--port", "8000"]
