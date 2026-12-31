# ---------- Stage 1: builder (installs packages) ----------
FROM python:3.11-slim AS builder
WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---------- Stage 2: runtime (what you ship) ----------
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# System library needed by XGBoost (missing in slim)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python packages from the builder stage
COPY --from=builder /install /usr/local

# API source only. The registered Pipeline bundles the preprocessor,
# so models/ is NOT copied (it would be dead weight + skew risk).
COPY src/ ./src/

# Non-root user (defense in depth)
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser
 
EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]