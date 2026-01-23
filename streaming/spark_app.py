"""Main Spark Structured Streaming application for network traffic classification.

This application:
1. Consumes Zeek conn.log events from Kafka
2. Transforms them to ML features
3. Runs real-time inference using the trained model
4. Publishes predictions and alerts to Kafka topics
5. Exports metrics to Prometheus
"""

import os
import json
import time
import logging
from datetime import datetime
from typing import Any

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StringType,
    IntegerType,
    DoubleType,
    BooleanType,
    MapType,
    StructType,
    StructField,
)
from pyspark.ml import PipelineModel
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassificationModel

from feature_transformer import (
    transform_zeek_to_features,
    get_model_feature_columns,
    ZEEK_CONN_SCHEMA,
)
from metrics_exporter import get_metrics_exporter

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Label mapping from src/constants.py
LABEL_MAP = {
    0: "Normal",
    1: "VPN",
    2: "Proxy",
    3: "Torrent",
}

# Configuration from environment
KAFKA_BOOTSTRAP_SERVERS = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "kafka:29092")
KAFKA_INPUT_TOPIC = os.environ.get("KAFKA_INPUT_TOPIC", "zeek-conn-raw")
KAFKA_PREDICTIONS_TOPIC = os.environ.get("KAFKA_PREDICTIONS_TOPIC", "traffic-predictions")
KAFKA_ALERTS_TOPIC = os.environ.get("KAFKA_ALERTS_TOPIC", "traffic-alerts")
MODEL_PATH = os.environ.get("MODEL_PATH", "/app/models/traffic_classifier_spark")
CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.90"))
CHECKPOINT_PATH = os.environ.get("CHECKPOINT_PATH", "/tmp/spark-checkpoints")


def create_spark_session() -> SparkSession:
    """Create and configure Spark session.

    Returns:
        Configured SparkSession
    """
    spark = (
        SparkSession.builder
        .appName("NetworkTrafficDetection")
        .config("spark.sql.streaming.checkpointLocation", CHECKPOINT_PATH)
        .config("spark.sql.shuffle.partitions", "12")
        .config("spark.streaming.kafka.maxRatePerPartition", "10000")
        .config("spark.sql.streaming.metricsEnabled", "true")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")
    return spark


def load_model(model_path: str) -> tuple[PipelineModel, list[str], str]:
    """Load the trained ML model.

    Args:
        model_path: Path to saved Spark ML model

    Returns:
        Tuple of (model, feature_names, model_version)
    """
    logger.info(f"Loading model from {model_path}")

    # Load the pipeline model
    model = PipelineModel.load(model_path)

    # Load metadata
    metadata_path = os.path.join(model_path, "metadata.json")
    if os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        feature_names = metadata.get("feature_names", get_model_feature_columns())
        model_version = metadata.get("version", "unknown")
    else:
        feature_names = get_model_feature_columns()
        model_version = "unknown"

    logger.info(f"Loaded model version: {model_version}")
    return model, feature_names, model_version


def create_prediction_udf(model: PipelineModel, feature_names: list[str]):
    """Create a UDF for batch prediction.

    Args:
        model: Trained Spark ML model
        feature_names: List of feature column names

    Returns:
        Prediction function
    """
    # Get the RandomForest model from the pipeline
    rf_model = None
    for stage in model.stages:
        if isinstance(stage, RandomForestClassificationModel):
            rf_model = stage
            break

    if rf_model is None:
        raise ValueError("Could not find RandomForestClassificationModel in pipeline")

    return model


def process_batch(
    df: DataFrame,
    model: PipelineModel,
    feature_names: list[str],
    model_version: str,
    metrics: Any,
) -> None:
    """Process a micro-batch of records.

    Args:
        df: Batch DataFrame
        model: ML model for prediction
        feature_names: Feature column names
        model_version: Model version string
        metrics: Metrics exporter instance
    """
    batch_start = time.time()
    batch_size = df.count()

    if batch_size == 0:
        return

    logger.info(f"Processing batch of {batch_size} records")

    # Transform features
    features_df = transform_zeek_to_features(df)

    # Create feature vector
    assembler = VectorAssembler(
        inputCols=feature_names,
        outputCol="features",
        handleInvalid="keep"
    )
    features_df = assembler.transform(features_df)

    # Run predictions
    inference_start = time.time()
    predictions_df = model.transform(features_df)
    inference_time = time.time() - inference_start

    # Extract prediction results
    predictions_df = predictions_df.withColumn(
        "predicted_label",
        F.col("prediction").cast(IntegerType())
    )

    # Map label to class name
    label_map_expr = F.when(F.col("predicted_label") == 0, "Normal") \
        .when(F.col("predicted_label") == 1, "VPN") \
        .when(F.col("predicted_label") == 2, "Proxy") \
        .when(F.col("predicted_label") == 3, "Torrent") \
        .otherwise("Unknown")
    predictions_df = predictions_df.withColumn("predicted_class", label_map_expr)

    # Extract confidence (max probability)
    predictions_df = predictions_df.withColumn(
        "confidence",
        F.array_max(F.col("probability").cast("array<double>"))
    )

    # Determine if alert should be triggered
    predictions_df = predictions_df.withColumn(
        "is_alert",
        (F.col("confidence") >= CONFIDENCE_THRESHOLD) &
        (F.col("predicted_label") != 0)  # Not normal traffic
    )

    # Add alert reason
    predictions_df = predictions_df.withColumn(
        "alert_reason",
        F.when(
            F.col("is_alert"),
            F.concat(
                F.lit("High confidence "),
                F.col("predicted_class"),
                F.lit(" traffic detected ("),
                F.format_number(F.col("confidence") * 100, 1),
                F.lit("%)")
            )
        ).otherwise(F.lit(None))
    )

    # Add metadata
    predictions_df = predictions_df.withColumn("model_version", F.lit(model_version))
    predictions_df = predictions_df.withColumn(
        "inference_latency_ms",
        F.lit(inference_time * 1000 / batch_size)
    )

    # Create probability map
    predictions_df = predictions_df.withColumn(
        "probabilities",
        F.create_map(
            F.lit("Normal"), F.col("probability").getItem(0),
            F.lit("VPN"), F.col("probability").getItem(1),
            F.lit("Proxy"), F.col("probability").getItem(2),
            F.lit("Torrent"), F.col("probability").getItem(3),
        )
    )

    # Select output columns for predictions topic
    output_df = predictions_df.select(
        F.col("flow_id"),
        F.col("timestamp"),
        F.col("src_ip"),
        F.col("dst_ip"),
        F.col("src_port"),
        F.col("dst_port"),
        F.col("protocol"),
        F.col("predicted_label"),
        F.col("predicted_class"),
        F.col("confidence"),
        F.col("probabilities"),
        F.col("model_version"),
        F.col("inference_latency_ms"),
        F.col("is_alert"),
        F.col("alert_reason"),
    )

    # Write all predictions to predictions topic
    output_df.selectExpr("to_json(struct(*)) AS value") \
        .write \
        .format("kafka") \
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP_SERVERS) \
        .option("topic", KAFKA_PREDICTIONS_TOPIC) \
        .save()

    # Write alerts to alerts topic
    alerts_df = output_df.filter(F.col("is_alert") == True)
    alerts_count = alerts_df.count()
    if alerts_count > 0:
        alerts_df.selectExpr("to_json(struct(*)) AS value") \
            .write \
            .format("kafka") \
            .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP_SERVERS) \
            .option("topic", KAFKA_ALERTS_TOPIC) \
            .save()
        logger.info(f"Published {alerts_count} alerts")

    # Update metrics
    batch_time = time.time() - batch_start
    metrics.record_batch(
        batch_size=batch_size,
        processing_time=batch_time,
        flows_per_second=batch_size / batch_time if batch_time > 0 else 0,
    )
    metrics.record_inference_latency(inference_time / batch_size if batch_size > 0 else 0)

    # Record prediction counts
    prediction_counts = output_df.groupBy("predicted_class").count().collect()
    for row in prediction_counts:
        for _ in range(row["count"]):
            metrics.record_flow_processed("success")

    # Calculate average confidence for drift detection
    avg_conf = output_df.agg(F.avg("confidence")).collect()[0][0]
    if avg_conf:
        metrics.record_avg_confidence(avg_conf)

    metrics.push_metrics()
    logger.info(f"Batch processed in {batch_time:.2f}s ({batch_size/batch_time:.0f} flows/sec)")


def main():
    """Main entry point for the streaming application."""
    logger.info("Starting Network Traffic Detection Streaming Application")
    logger.info(f"Kafka: {KAFKA_BOOTSTRAP_SERVERS}")
    logger.info(f"Input topic: {KAFKA_INPUT_TOPIC}")
    logger.info(f"Model path: {MODEL_PATH}")

    # Initialize Spark
    spark = create_spark_session()

    # Load model
    model, feature_names, model_version = load_model(MODEL_PATH)

    # Initialize metrics
    metrics = get_metrics_exporter()
    metrics.record_model_version(model_version)

    # Create streaming DataFrame from Kafka
    stream_df = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP_SERVERS)
        .option("subscribe", KAFKA_INPUT_TOPIC)
        .option("startingOffsets", "latest")
        .option("failOnDataLoss", "false")
        .load()
    )

    # Parse JSON from Kafka value
    parsed_df = stream_df.select(
        F.from_json(
            F.col("value").cast("string"),
            ZEEK_CONN_SCHEMA
        ).alias("data")
    ).select("data.*")

    # Filter out null/empty records
    parsed_df = parsed_df.filter(F.col("uid").isNotNull())

    # Process each micro-batch
    query = (
        parsed_df.writeStream
        .foreachBatch(
            lambda df, epoch_id: process_batch(
                df, model, feature_names, model_version, metrics
            )
        )
        .option("checkpointLocation", f"{CHECKPOINT_PATH}/streaming")
        .trigger(processingTime="5 seconds")
        .start()
    )

    logger.info("Streaming query started, waiting for data...")

    # Wait for termination
    query.awaitTermination()


if __name__ == "__main__":
    main()
