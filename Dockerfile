# Lightweight Python 3.11 base image
FROM python:3.11-slim

# Prevent Python from writing .pyc files & buffer logs directly to stdout
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install minimal system library required by XGBoost (libgomp1)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install lightweight API serving dependencies
COPY requirements-api.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-api.txt

# Copy API code and trained model artifacts
COPY api/ ./api/
COPY models/ ./models/

# Expose port 8000 (cloud platforms like Render/Azure also inject $PORT)
EXPOSE 8000

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]