# Network Traffic Detection

Real-time detection of **VPN, Proxy, and Torrent** traffic using machine learning. This system uses **Flow-Based Statistical Analysis** instead of Deep Packet Inspection (DPI), enabling detection of encrypted tunnels that hide behind standard ports.

## Architecture Overview

```
pfSense (Router/FW)
       │ (span/mirror port)
       ▼
Zeek (Network Monitor)
       │ (Kafka producer)
       ▼
Kafka + Schema Registry
       │ (Structured Streaming)
       ▼
Spark ML (Real-time inference + Online Learning)
       │
       ├──────────────────┐
       ▼                  ▼
Prometheus → Grafana    PostgreSQL
(Monitoring)            (Model Registry + Feedback)
       │
       ▼
Label Service (Human-in-the-loop)
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| Network Monitor | Zeek 6.0 |
| Message Streaming | Apache Kafka |
| Stream Processing | Apache Spark 3.5 (Structured Streaming) |
| ML Framework | Scikit-Learn / Spark ML |
| Model Registry | PostgreSQL |
| Monitoring | Prometheus + Grafana |
| Label Service | FastAPI |
| Container Orchestration | Docker Compose |

## Quick Start

### Prerequisites

- Docker and Docker Compose
- 8GB+ RAM recommended
- Network interface with traffic to monitor (for production)

### 1. Start Infrastructure

```bash
# Clone the repository
cd network_traffic_detection

# Copy environment template
cp .env.example .env

# Start core infrastructure
docker-compose up -d zookeeper kafka schema-registry prometheus grafana postgres

# Wait for Kafka to be ready, then initialize topics
docker-compose up kafka-init
```

### 2. Train and Export Model

```bash
# Generate training dataset from PCAP captures
docker-compose --profile dataset up dataset-generator

# Train the model
docker-compose --profile training up trainer

# Export to Spark format
python scripts/export_model_to_spark.py \
  --input models/traffic_classifier.pkl \
  --output models/traffic_classifier_spark
```

### 3. Start Streaming Pipeline

```bash
# Start Spark cluster
docker-compose up -d spark-master spark-worker-1 spark-worker-2

# Start streaming inference job
docker-compose up -d spark-streaming
```

### 4. Production Mode (with Zeek)

```bash
# Configure network interface in .env
echo "ZEEK_INTERFACE=eth0" >> .env

# Start Zeek network monitor
docker-compose --profile production up -d zeek
```

### 5. Access Dashboards

- **Grafana**: http://localhost:3000 (admin/admin)
- **Prometheus**: http://localhost:9090
- **Spark Master UI**: http://localhost:8080
- **Label Service**: http://localhost:8085 (with `--profile labeling`)

## Project Structure

```
network_traffic_detection/
├── docker-compose.yml          # Full stack orchestration
├── .env.example                # Environment template
├── Dockerfile                  # Legacy detector container
├── Dockerfile.spark            # Spark streaming container
│
├── src/                        # Core ML module
│   ├── features.py             # Feature extraction
│   ├── constants.py            # Label mappings
│   ├── train.py                # Model training
│   ├── detector.py             # Legacy live detector
│   └── dataset_generator.py    # Training data generation
│
├── streaming/                  # Spark streaming module
│   ├── spark_app.py            # Main streaming job
│   ├── feature_transformer.py  # Zeek → ML features
│   ├── online_learner.py       # Continuous retraining
│   ├── model_manager.py        # Version control
│   └── metrics_exporter.py     # Prometheus metrics
│
├── zeek/                       # Zeek configuration
│   ├── Dockerfile
│   ├── local.zeek              # Base config
│   └── kafka-plugin.zeek       # Kafka producer
│
├── kafka/schemas/              # Avro schemas
│   ├── zeek_conn.avsc
│   ├── traffic_features.avsc
│   ├── prediction.avsc
│   └── feedback.avsc
│
├── grafana/                    # Dashboard config
│   └── provisioning/
│       ├── dashboards/         # JSON dashboards
│       └── datasources/        # Data source config
│
├── prometheus/                 # Monitoring config
│   ├── prometheus.yml
│   └── alerts/
│       └── traffic_alerts.yml
│
├── label_service/              # Human-in-the-loop UI
│   ├── app.py                  # FastAPI application
│   └── templates/              # HTML templates
│
├── model_registry/             # Model versioning
│   ├── registry.py
│   └── migrations/init.sql
│
└── scripts/
    ├── init_kafka_topics.sh
    └── export_model_to_spark.py
```

## Kafka Topics

| Topic | Purpose | Retention |
|-------|---------|-----------|
| `zeek-conn-raw` | Raw Zeek conn.log events | 7 days |
| `traffic-features` | Extracted ML features | 24 hours |
| `traffic-predictions` | Model predictions | 30 days |
| `traffic-alerts` | High-confidence detections | 90 days |
| `model-feedback` | Human labels for retraining | Indefinite |

## Traffic Classes

| Label | Class | Description |
|-------|-------|-------------|
| 0 | Normal | Regular network traffic |
| 1 | VPN | Virtual Private Network tunnels |
| 2 | Proxy | Anonymization proxy services |
| 3 | Torrent | BitTorrent P2P traffic |

## Alerting Rules

| Alert | Condition | Severity |
|-------|-----------|----------|
| HighVPNTrafficRate | VPN detections > 100/5min | Warning |
| TorrentTrafficDetected | Any torrent detection | Critical |
| ModelAccuracyDegraded | Avg confidence < 85% for 15min | Warning |
| ConceptDriftDetected | Avg confidence < 75% for 30min | Warning |
| SparkJobFailed | Job not running for 5min | Critical |

## Online Learning

The system supports continuous model improvement:

1. **Feedback Collection**: Human labels submitted via Label Service
2. **Mini-batch Accumulation**: Buffer 1000+ samples before retraining
3. **Periodic Retraining**: Full model retrain every 6 hours
4. **Hot-swap Deployment**: New model deployed without downtime
5. **Concept Drift Detection**: Monitor prediction confidence

### Using the Label Service

```bash
# Start the label service
docker-compose --profile labeling up -d label-service

# Access at http://localhost:8085
```

Features:
- Browse recent predictions
- Filter by class and confidence
- Submit corrections
- View accuracy statistics
- Confusion matrix visualization

---

# Technical Documentation

## Mathematical Foundation: Shannon Entropy

The core of obfuscation detection relies on measuring randomness:

$$H = -\sum_{i=1}^{n} p(x_i) \log_2 p(x_i)$$

- **Standard Web Traffic**: Lower entropy ($H \approx 4.0 - 6.0$) due to protocol headers
- **Encrypted Tunnels**: Maximum entropy ($H \approx 7.8 - 7.99$) - indistinguishable from random noise

## Feature Engineering

Key features for classification:

| Feature | Description | Significance |
|---------|-------------|--------------|
| `bidirectional_duration_ms` | Total flow time | VPNs/Torrents create long-lived connections |
| `byte_ratio` | Upload/download ratio | Identifies P2P symmetric traffic |
| `packets_per_second` | Packet rate | Distinguishes streaming vs. bulk transfer |
| `avg_packet_size` | Mean packet size | Protocol fingerprinting |

### Zeek to Feature Mapping

```python
ZEEK_TO_FEATURE = {
    'duration * 1000': 'bidirectional_duration_ms',
    'orig_bytes': 'src2dst_bytes',
    'resp_bytes': 'dst2src_bytes',
    'orig_pkts': 'src2dst_packets',
    'resp_pkts': 'dst2src_packets',
    'proto': 'protocol',  # tcp=6, udp=17, icmp=1
}
```

## Training & Validation

- **K-Fold Cross-Validation**: 5-fold stratified CV
- **GridSearchCV**: Hyperparameter tuning for RandomForest
- **Feature Alignment**: Consistent feature ordering between training and inference
- **Data Leakage Prevention**: IP/MAC addresses excluded from features

## Adversarial Defense

Tested against obfuscation tools:

| Tool | Detection Method |
|------|------------------|
| Obfsproxy | Entropy + IAT analysis |
| Shadowsocks | Entropy + flow duration |
| Stunnel | Burstiness patterns |
| WireGuard | Packet size distribution |

## API Reference

### Prometheus Metrics

| Metric | Type | Description |
|--------|------|-------------|
| `ntd_flows_processed_total` | Counter | Total flows processed |
| `ntd_predictions_total` | Counter | Predictions by class |
| `ntd_alerts_total` | Counter | Alerts triggered |
| `ntd_inference_latency_seconds` | Histogram | Model inference time |
| `ntd_avg_confidence` | Gauge | Rolling average confidence |

### Label Service Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/predictions` | GET | List predictions for labeling |
| `/predictions/{id}` | GET | Single prediction details |
| `/feedback` | POST | Submit label correction |
| `/stats` | GET | Feedback statistics |
| `/metrics` | GET | Prometheus metrics |
| `/health` | GET | Health check |

## Configuration

### Environment Variables

```bash
# Kafka
KAFKA_BOOTSTRAP_SERVERS=kafka:9092

# Spark
SPARK_MASTER_URL=spark://spark-master:7077
SPARK_EXECUTOR_MEMORY=2g

# Model
MODEL_PATH=/app/models/traffic_classifier_spark
CONFIDENCE_THRESHOLD=0.90

# PostgreSQL
POSTGRES_HOST=postgres
POSTGRES_DB=model_registry
POSTGRES_USER=registry
POSTGRES_PASSWORD=changeme

# Online Learning
MIN_FEEDBACK_SAMPLES=1000
RETRAIN_INTERVAL_HOURS=6
DRIFT_CONFIDENCE_THRESHOLD=0.75
```

## Development

### Running Tests

```bash
pytest tests/ -v --cov=src
```

### Building Images

```bash
# Build all images
docker-compose build

# Build specific service
docker-compose build spark-streaming
```

### Viewing Logs

```bash
# All services
docker-compose logs -f

# Specific service
docker-compose logs -f spark-streaming
```

## Troubleshooting

### Kafka Connection Issues

```bash
# Check Kafka is running
docker-compose logs kafka

# List topics
docker-compose exec kafka kafka-topics --list --bootstrap-server localhost:9092
```

### Spark Job Failures

```bash
# Check Spark logs
docker-compose logs spark-streaming

# Access Spark UI at http://localhost:8080
```

### Model Not Loading

```bash
# Verify model exists
ls -la models/traffic_classifier_spark/

# Check model metadata
cat models/traffic_classifier_spark/metadata.json
```

## License

MIT License

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests
5. Submit a pull request
