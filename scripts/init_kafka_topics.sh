#!/bin/bash
# Initialize Kafka topics for Network Traffic Detection streaming pipeline

set -e

KAFKA_BOOTSTRAP="${KAFKA_BOOTSTRAP_SERVERS:-kafka:9092}"

echo "Waiting for Kafka to be ready..."
cub kafka-ready -b "$KAFKA_BOOTSTRAP" 1 60

echo "Creating Kafka topics..."

# Raw Zeek connection logs
kafka-topics --bootstrap-server "$KAFKA_BOOTSTRAP" --create --if-not-exists \
    --topic zeek-conn-raw \
    --partitions 12 \
    --replication-factor 1 \
    --config retention.ms=604800000 \
    --config cleanup.policy=delete

# Extracted ML features
kafka-topics --bootstrap-server "$KAFKA_BOOTSTRAP" --create --if-not-exists \
    --topic traffic-features \
    --partitions 12 \
    --replication-factor 1 \
    --config retention.ms=86400000 \
    --config cleanup.policy=delete

# Model predictions
kafka-topics --bootstrap-server "$KAFKA_BOOTSTRAP" --create --if-not-exists \
    --topic traffic-predictions \
    --partitions 6 \
    --replication-factor 1 \
    --config retention.ms=2592000000 \
    --config cleanup.policy=delete

# High-confidence alerts
kafka-topics --bootstrap-server "$KAFKA_BOOTSTRAP" --create --if-not-exists \
    --topic traffic-alerts \
    --partitions 3 \
    --replication-factor 1 \
    --config retention.ms=7776000000 \
    --config cleanup.policy=delete

# Human feedback for retraining
kafka-topics --bootstrap-server "$KAFKA_BOOTSTRAP" --create --if-not-exists \
    --topic model-feedback \
    --partitions 3 \
    --replication-factor 1 \
    --config retention.ms=-1 \
    --config cleanup.policy=compact

echo "Listing all topics:"
kafka-topics --bootstrap-server "$KAFKA_BOOTSTRAP" --list

echo "Kafka topics initialized successfully!"
