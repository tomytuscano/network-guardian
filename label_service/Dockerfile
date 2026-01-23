# Label Service Dockerfile

FROM python:3.11-slim

WORKDIR /app

# Install dependencies
RUN pip install --no-cache-dir \
    fastapi==0.104.1 \
    uvicorn[standard]==0.24.0 \
    jinja2==3.1.2 \
    python-multipart==0.0.6 \
    kafka-python==2.0.2 \
    psycopg2-binary==2.9.9 \
    prometheus-client==0.19.0 \
    pydantic==2.5.2 \
    pydantic-settings==2.1.0

# Copy application code
COPY app.py /app/
COPY templates/ /app/templates/

# Create non-root user
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
