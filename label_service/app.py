"""Label Service - Human-in-the-loop feedback collection for model retraining.

FastAPI application that provides a web UI for reviewing network traffic
predictions and submitting corrections for model improvement.
"""

import os
import json
import uuid
import logging
from datetime import datetime
from typing import Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Form, HTTPException, Query
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from kafka import KafkaProducer, KafkaConsumer
from kafka.errors import KafkaError
import psycopg2
from psycopg2.extras import RealDictCursor
from psycopg2.pool import ThreadedConnectionPool
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response
from pydantic import BaseModel
from pydantic_settings import BaseSettings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Application settings from environment variables."""
    kafka_bootstrap_servers: str = "kafka:29092"
    postgres_host: str = "postgres"
    postgres_port: int = 5432
    postgres_db: str = "model_registry"
    postgres_user: str = "registry"
    postgres_password: str = ""
    secret_key: str = "changeme"
    predictions_topic: str = "traffic-predictions"
    feedback_topic: str = "model-feedback"

    class Config:
        env_prefix = ""


settings = Settings()

# Prometheus metrics
feedback_submitted = Counter(
    "label_service_feedback_total",
    "Total feedback submissions",
    ["is_correct", "original_class", "corrected_class"]
)
feedback_latency = Histogram(
    "label_service_feedback_latency_seconds",
    "Time to submit feedback"
)
predictions_fetched = Counter(
    "label_service_predictions_fetched_total",
    "Total predictions fetched for labeling"
)

# Global resources
db_pool: ThreadedConnectionPool | None = None
kafka_producer: KafkaProducer | None = None

# Label mapping
LABEL_MAP = {
    0: "Normal",
    1: "VPN",
    2: "Proxy",
    3: "Torrent",
}
LABEL_REVERSE = {v: k for k, v in LABEL_MAP.items()}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    global db_pool, kafka_producer

    # Initialize database pool
    try:
        db_pool = ThreadedConnectionPool(
            minconn=1,
            maxconn=10,
            host=settings.postgres_host,
            port=settings.postgres_port,
            dbname=settings.postgres_db,
            user=settings.postgres_user,
            password=settings.postgres_password,
        )
        logger.info("Database connection pool initialized")
    except Exception as e:
        logger.error(f"Failed to initialize database pool: {e}")

    # Initialize Kafka producer
    try:
        kafka_producer = KafkaProducer(
            bootstrap_servers=settings.kafka_bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            acks="all",
        )
        logger.info("Kafka producer initialized")
    except KafkaError as e:
        logger.error(f"Failed to initialize Kafka producer: {e}")

    yield

    # Cleanup
    if db_pool:
        db_pool.closeall()
    if kafka_producer:
        kafka_producer.close()


app = FastAPI(
    title="Network Traffic Label Service",
    description="Human-in-the-loop labeling for ML model improvement",
    version="1.0.0",
    lifespan=lifespan,
)

templates = Jinja2Templates(directory="templates")


def get_db_connection():
    """Get database connection from pool."""
    if db_pool is None:
        raise HTTPException(status_code=503, detail="Database not available")
    return db_pool.getconn()


def release_db_connection(conn):
    """Return connection to pool."""
    if db_pool:
        db_pool.putconn(conn)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Home page with labeling interface."""
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "label_map": LABEL_MAP}
    )


@app.get("/predictions", response_class=HTMLResponse)
async def list_predictions(
    request: Request,
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    class_filter: str | None = None,
    min_confidence: float = Query(0.0, ge=0.0, le=1.0),
    max_confidence: float = Query(1.0, ge=0.0, le=1.0),
):
    """List recent predictions for labeling."""
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            # Build query with filters
            where_clauses = ["1=1"]
            params = []

            if class_filter:
                where_clauses.append("predicted_class = %s")
                params.append(class_filter)

            if min_confidence > 0:
                where_clauses.append("confidence >= %s")
                params.append(min_confidence)

            if max_confidence < 1:
                where_clauses.append("confidence <= %s")
                params.append(max_confidence)

            where_sql = " AND ".join(where_clauses)

            # Get total count
            cur.execute(
                f"SELECT COUNT(*) FROM prediction_log WHERE {where_sql}",
                params
            )
            total = cur.fetchone()["count"]

            # Get paginated results
            offset = (page - 1) * per_page
            cur.execute(
                f"""
                SELECT id, flow_id, src_ip, dst_ip, src_port, dst_port,
                       predicted_label, predicted_class, confidence,
                       is_alert, created_at
                FROM prediction_log
                WHERE {where_sql}
                ORDER BY created_at DESC
                LIMIT %s OFFSET %s
                """,
                params + [per_page, offset]
            )
            predictions = cur.fetchall()

            predictions_fetched.inc(len(predictions))

    finally:
        release_db_connection(conn)

    total_pages = (total + per_page - 1) // per_page

    return templates.TemplateResponse(
        "predictions.html",
        {
            "request": request,
            "predictions": predictions,
            "page": page,
            "per_page": per_page,
            "total": total,
            "total_pages": total_pages,
            "class_filter": class_filter,
            "min_confidence": min_confidence,
            "max_confidence": max_confidence,
            "label_map": LABEL_MAP,
        }
    )


@app.get("/predictions/{prediction_id}", response_class=HTMLResponse)
async def get_prediction(request: Request, prediction_id: int):
    """Get single prediction details for labeling."""
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT p.*, f.features
                FROM prediction_log p
                LEFT JOIN traffic_features_log f ON p.flow_id = f.flow_id
                WHERE p.id = %s
                """,
                (prediction_id,)
            )
            prediction = cur.fetchone()

            if not prediction:
                raise HTTPException(status_code=404, detail="Prediction not found")

            # Check if already labeled
            cur.execute(
                "SELECT * FROM model_feedback WHERE flow_id = %s",
                (prediction["flow_id"],)
            )
            existing_feedback = cur.fetchone()

    finally:
        release_db_connection(conn)

    return templates.TemplateResponse(
        "prediction_detail.html",
        {
            "request": request,
            "prediction": prediction,
            "existing_feedback": existing_feedback,
            "label_map": LABEL_MAP,
        }
    )


class FeedbackSubmission(BaseModel):
    """Feedback submission model."""
    flow_id: str
    original_prediction: int
    original_confidence: float
    corrected_label: int
    features: dict[str, float] = {}
    notes: str | None = None
    labeler_id: str | None = None


@app.post("/feedback")
async def submit_feedback(
    flow_id: str = Form(...),
    original_prediction: int = Form(...),
    original_confidence: float = Form(...),
    corrected_label: int = Form(...),
    notes: str = Form(""),
    labeler_id: str = Form(""),
):
    """Submit feedback for a prediction."""
    with feedback_latency.time():
        is_correct = original_prediction == corrected_label
        original_class = LABEL_MAP.get(original_prediction, "Unknown")
        corrected_class = LABEL_MAP.get(corrected_label, "Unknown")

        # Get features from database
        features = {}
        conn = get_db_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    "SELECT features FROM traffic_features_log WHERE flow_id = %s",
                    (flow_id,)
                )
                result = cur.fetchone()
                if result and result.get("features"):
                    features = result["features"]
        finally:
            release_db_connection(conn)

        # Create feedback record
        feedback = {
            "feedback_id": str(uuid.uuid4()),
            "flow_id": flow_id,
            "timestamp": int(datetime.now().timestamp() * 1000),
            "original_prediction": original_prediction,
            "original_confidence": original_confidence,
            "corrected_label": corrected_label,
            "corrected_class": corrected_class,
            "is_correct": is_correct,
            "features": features,
            "labeler_id": labeler_id or None,
            "notes": notes or None,
        }

        # Send to Kafka
        if kafka_producer:
            try:
                kafka_producer.send(settings.feedback_topic, value=feedback)
                kafka_producer.flush()
                logger.info(f"Feedback submitted for flow {flow_id}")
            except KafkaError as e:
                logger.error(f"Failed to send feedback to Kafka: {e}")
                raise HTTPException(status_code=500, detail="Failed to submit feedback")

        # Also store in database
        conn = get_db_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO model_feedback
                    (feedback_id, flow_id, original_prediction, corrected_label,
                     is_correct, confidence, features, labeler_id, notes, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (feedback_id) DO NOTHING
                    """,
                    (
                        feedback["feedback_id"],
                        flow_id,
                        original_prediction,
                        corrected_label,
                        is_correct,
                        original_confidence,
                        json.dumps(features),
                        labeler_id or None,
                        notes or None,
                        datetime.now(),
                    )
                )
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to store feedback in database: {e}")
            conn.rollback()
        finally:
            release_db_connection(conn)

        # Update metrics
        feedback_submitted.labels(
            is_correct=str(is_correct),
            original_class=original_class,
            corrected_class=corrected_class
        ).inc()

    return RedirectResponse(url="/predictions", status_code=303)


@app.get("/feedback", response_class=HTMLResponse)
async def list_feedback(
    request: Request,
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
):
    """List submitted feedback."""
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            # Get total count
            cur.execute("SELECT COUNT(*) FROM model_feedback")
            total = cur.fetchone()["count"]

            # Get paginated results
            offset = (page - 1) * per_page
            cur.execute(
                """
                SELECT id, feedback_id, flow_id, original_prediction,
                       corrected_label, is_correct, confidence,
                       labeler_id, notes, created_at
                FROM model_feedback
                ORDER BY created_at DESC
                LIMIT %s OFFSET %s
                """,
                (per_page, offset)
            )
            feedback_list = cur.fetchall()

    finally:
        release_db_connection(conn)

    total_pages = (total + per_page - 1) // per_page

    return templates.TemplateResponse(
        "feedback_list.html",
        {
            "request": request,
            "feedback_list": feedback_list,
            "page": page,
            "per_page": per_page,
            "total": total,
            "total_pages": total_pages,
            "label_map": LABEL_MAP,
        }
    )


@app.get("/stats", response_class=HTMLResponse)
async def feedback_stats(request: Request):
    """Display feedback statistics."""
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            # Overall stats
            cur.execute(
                """
                SELECT
                    COUNT(*) as total_feedback,
                    SUM(CASE WHEN is_correct THEN 1 ELSE 0 END) as correct_count,
                    AVG(confidence) as avg_confidence
                FROM model_feedback
                """
            )
            overall = cur.fetchone()

            # Stats by original class
            cur.execute(
                """
                SELECT
                    original_prediction,
                    COUNT(*) as count,
                    SUM(CASE WHEN is_correct THEN 1 ELSE 0 END) as correct,
                    AVG(confidence) as avg_confidence
                FROM model_feedback
                GROUP BY original_prediction
                ORDER BY original_prediction
                """
            )
            by_class = cur.fetchall()

            # Confusion matrix data
            cur.execute(
                """
                SELECT
                    original_prediction,
                    corrected_label,
                    COUNT(*) as count
                FROM model_feedback
                GROUP BY original_prediction, corrected_label
                ORDER BY original_prediction, corrected_label
                """
            )
            confusion_data = cur.fetchall()

    finally:
        release_db_connection(conn)

    # Calculate accuracy
    accuracy = None
    if overall["total_feedback"] and overall["total_feedback"] > 0:
        accuracy = overall["correct_count"] / overall["total_feedback"]

    return templates.TemplateResponse(
        "stats.html",
        {
            "request": request,
            "overall": overall,
            "accuracy": accuracy,
            "by_class": by_class,
            "confusion_data": confusion_data,
            "label_map": LABEL_MAP,
        }
    )


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )


@app.get("/health")
async def health():
    """Health check endpoint."""
    health_status = {"status": "healthy", "checks": {}}

    # Check database
    try:
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
        release_db_connection(conn)
        health_status["checks"]["database"] = "ok"
    except Exception as e:
        health_status["checks"]["database"] = f"error: {str(e)}"
        health_status["status"] = "unhealthy"

    # Check Kafka
    if kafka_producer:
        health_status["checks"]["kafka"] = "ok"
    else:
        health_status["checks"]["kafka"] = "not connected"
        health_status["status"] = "degraded"

    status_code = 200 if health_status["status"] == "healthy" else 503
    return Response(
        content=json.dumps(health_status),
        media_type="application/json",
        status_code=status_code
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
