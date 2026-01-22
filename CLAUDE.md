# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A machine learning pipeline for detecting VPN, Proxy, and Torrent traffic using flow-based statistical analysis instead of Deep Packet Inspection (DPI). Uses Shannon Entropy and packet timing patterns to identify encrypted tunnels.

## Project Structure

```
network_traffic_detection/
├── config/
│   └── config.yaml           # Centralized configuration
├── src/
│   ├── __init__.py
│   ├── config.py             # Config loader with env override support
│   ├── constants.py          # Shared constants (LABEL_MAP, etc.)
│   ├── features.py           # Feature extraction & entropy calculation
│   ├── dataset_generator.py  # Dataset generation from PCAPs
│   ├── train.py              # Model training with scaling & metrics
│   └── detector.py           # Live traffic detection
├── tests/
│   ├── conftest.py           # Pytest fixtures
│   ├── test_features.py
│   ├── test_dataset.py
│   └── test_detector.py
├── models/                   # Model artifacts directory
├── logs/                     # Log files directory
├── captures/                 # PCAP files for training (not in repo)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── network-guardian.service  # Systemd unit file
```

## Commands

### Installation
```bash
pip install -r requirements.txt
```

### Full Pipeline (New Structure)
```bash
# Generate dataset from PCAP files
python -m src.dataset_generator --captures-dir ./captures --output training_data.csv

# Train model
python -m src.train --input training_data.csv --output models/traffic_classifier.pkl

# Run live detection (requires root)
sudo python -m src.detector --interface eth0
```

### Testing
```bash
# Run all tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ --cov=src --cov-report=html
```

### Docker
```bash
# Build image
docker build -t network-guardian .

# Run with docker-compose
docker-compose up -d

# Generate dataset (one-shot)
docker-compose --profile dataset up dataset-generator

# Train model (one-shot)
docker-compose --profile training up trainer
```

### Legacy Scripts (Preserved)
The original scripts in the root directory are preserved for reference:
- `dataset_generator.py` - Original dataset generator
- `train_model.py` - Original training script
- `network_guardian.py` - Original detector
- `run_pipeline.sh` - Original pipeline script

## Architecture

### Core Components

1. **Config Module** (`src/config.py`): Hierarchical configuration loading
   - Defaults → `config/config.yaml` → Environment variables (`NTD_*`) → CLI arguments

2. **Constants Module** (`src/constants.py`): Single source of truth
   - `LABEL_MAP`: Traffic category labels `{normal: 0, vpn: 1, proxy: 2, torrent: 3}`
   - `EXCLUDE_FEATURES`: Features excluded from training (IPs, MACs, timestamps)

3. **Feature Extractor** (`src/features.py`): Consistent feature extraction
   - Used by both training and inference to guarantee feature parity
   - Includes Shannon entropy calculation and engineered features
   - Handles missing features gracefully

4. **Dataset Generator** (`src/dataset_generator.py`): PCAP to CSV conversion
   - Progress bars with tqdm
   - Class balancing (undersample/oversample)
   - Data validation (NaN, infinity handling)

5. **Trainer** (`src/train.py`): Model training with best practices
   - Feature scaling with `StandardScaler`
   - Class imbalance handling via `class_weight='balanced'`
   - Stratified K-Fold cross-validation
   - ROC-AUC and precision-recall metrics
   - Single artifact containing model, scaler, features, and metadata

6. **Detector** (`src/detector.py`): Live traffic detection
   - Graceful shutdown with signal handlers
   - Statistics collection and periodic reporting
   - PCAP mode for testing (`--pcap` flag)
   - Configurable confidence threshold

### Model Artifact Structure
```python
{
    'model': RandomForestClassifier,
    'scaler': StandardScaler,
    'feature_names': ['feature1', 'feature2', ...],
    'label_map': {0: 'Normal', 1: 'VPN', 2: 'Proxy', 3: 'Torrent'},
    'metadata': {
        'trained_at': 'ISO timestamp',
        'metrics': {'accuracy': 0.95, 'f1_score': 0.94, ...},
        'hyperparameters': {...},
        'feature_importance': {...}
    }
}
```

### Key Design Decisions

- **Single Model Artifact**: Bundles model, scaler, features, and metadata in one `.pkl` file to prevent version mismatches
- **Shared FeatureExtractor**: Same class used in training and inference guarantees feature parity
- **Config Hierarchy**: `config.yaml` → env vars → CLI args (each overrides previous)
- **Graceful Degradation**: If optional features fail, log warning but continue operation

### Critical Features for Detection

| Feature | Purpose |
|---------|---------|
| `bidirectional_duration_ms` | Long-lived connections indicate tunnels |
| `bidirectional_stddev_piat_ms` | Packet inter-arrival time variance detects automated patterns |
| `payload_size_entropy` | High entropy indicates encrypted/obfuscated traffic |
| `byte_ratio` | Upload/download ratio patterns (torrents have high upload) |
| `src2dst_packets` | Heavy upload pattern indicates P2P/torrent |

## Configuration

### Environment Variables
All config values can be overridden with `NTD_` prefix:
```bash
export NTD_INTERFACE=wlan0
export NTD_CONFIDENCE_THRESHOLD=0.95
export NTD_MODEL_PATH=/path/to/model.pkl
```

### Config File (`config/config.yaml`)
```yaml
interface: eth0
confidence_threshold: 0.90
model_path: models/traffic_classifier.pkl
log_file: logs/network_detections.log
stats_interval: 60
```

## Deployment

### Systemd Service
```bash
# Copy files
sudo cp -r src /opt/network-guardian/
sudo cp config/config.yaml /etc/network-guardian/
sudo cp network-guardian.service /etc/systemd/system/

# Enable and start
sudo systemctl daemon-reload
sudo systemctl enable network-guardian
sudo systemctl start network-guardian
```

### Docker
```bash
docker-compose up -d
```

Requires:
- `network_mode: host` for packet capture
- `CAP_NET_RAW` and `CAP_NET_ADMIN` capabilities
- Model file mounted at `/app/models/traffic_classifier.pkl`
