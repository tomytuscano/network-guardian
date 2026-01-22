# Network Traffic Detection - Multi-stage Docker Build
# Requires network_mode: host for packet capture

# Build stage
FROM python:3.11-slim as builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libpcap-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for caching
COPY requirements.txt .
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /app/wheels -r requirements.txt

# Runtime stage
FROM python:3.11-slim

# Create non-root user
RUN groupadd -r guardian && useradd -r -g guardian guardian

WORKDIR /app

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpcap0.8 \
    && rm -rf /var/lib/apt/lists/*

# Copy wheels from builder
COPY --from=builder /app/wheels /wheels
RUN pip install --no-cache /wheels/*

# Copy application code
COPY src/ ./src/
COPY config/ ./config/

# Create directories for models and logs
RUN mkdir -p models logs && chown -R guardian:guardian /app

# Set capabilities for packet capture (when running as non-root)
# Note: Docker needs --cap-add=NET_RAW when running

# Switch to non-root user
USER guardian

# Environment variables (can be overridden)
ENV NTD_INTERFACE=eth0 \
    NTD_CONFIDENCE_THRESHOLD=0.90 \
    NTD_MODEL_PATH=/app/models/traffic_classifier.pkl \
    NTD_LOG_FILE=/app/logs/network_detections.log

# Health check - verify model file exists
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import joblib; joblib.load('${NTD_MODEL_PATH}')" || exit 1

# Default command
ENTRYPOINT ["python", "-m", "src.detector"]
CMD ["--interface", "eth0"]
