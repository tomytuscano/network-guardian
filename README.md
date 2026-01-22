## 🚀 Project Overview

This repository contains a machine learning pipeline designed to detect **VPN, Proxy, and Torrent** traffic in real-time. By moving away from Deep Packet Inspection (DPI) and focusing on **Flow-Based Statistical Analysis**, this system can identify encrypted tunnels that hide behind standard ports (like 443).

## 🛠️ Tech Stack

- **Traffic Analysis:** [NFStream](https://www.nfstream.org/)
- **ML Framework:** Scikit-Learn (Random Forest)
- **Language:** Python 3.9+
- **Deployment:** Systemd (Linux Daemon)

## 📊 Key Features

- **Entropy Analysis:** Calculates Shannon Entropy to detect obfuscated payloads.
- **Behavioral Fingerprinting:** Uses Packet Inter-Arrival Time (IAT) to distinguish human vs. tunnel behavior.
- **High Confidence Filtering:** Implementation of a 90% probability threshold to eliminate false positives.

------

# Technical Literature & Project Documentation

## 1. Mathematical Foundation: Shannon Entropy

The core of our obfuscation detection relies on the measure of randomness. For any given packet payload, we calculate:

$$H = -\sum_{i=1}^{n} p(x_i) \log_2 p(x_i)$$

- **Standard Web Traffic:** Generally exhibits lower entropy ($H \approx 4.0 - 6.0$) due to protocol headers and structured data.
- **Encrypted Tunnels:** Exhibit maximum entropy ($H \approx 7.8 - 7.99$) because encryption algorithms aim to make data indistinguishable from random noise.

## 2. Feature Engineering Logic

The model treats network traffic as a series of "flows" rather than individual packets. The following features were identified as the most impactful during our **GridSearchCV** tuning:

| **Feature Name**            | **Description**               | **Significance**                                |
| --------------------------- | ----------------------------- | ----------------------------------------------- |
| `bidirectional_duration_ms` | Total flow time               | VPNs/Torrents create long-lived connections.    |
| `stddev_piat`               | Std Dev of Inter-Arrival Time | Detects the "rhythm" of automated tunneling.    |
| `payload_entropy`           | Shannon Entropy               | Distinguishes encrypted vs. obfuscated data.    |
| `src2dst_packets`           | Packet count (Source to Dest) | Identifies the heavy upload nature of Torrents. |

## 3. Training & Validation Strategy

To ensure the model works on any network, we implemented the following safeguards:

- **K-Fold Cross-Validation:** The dataset is split into 5 folds. The model is trained 5 times, each time using a different fold as the test set.
- **Feature Alignment:** We utilize a serialized `feature_names.pkl` to ensure the live NFStreamer fetches attributes in the exact order the Random Forest model expects.
- **Data Leakage Prevention:** All hardware-specific identifiers (IP addresses, MAC addresses, specific timestamps) are dropped during preprocessing.

## 4. Adversarial Defense

The system was tested against "Red Team" obfuscation tools:

1. **Obfsproxy:** Scrambles packet headers. (Detected via entropy/IAT).
2. **Shadowsocks:** Mimics HTTPS. (Detected via entropy/flow duration).
3. **Stunnel:** Wraps traffic in TLS. (Detected via burstiness patterns).

## 5. Deployment Architecture

The production script `network_guardian.py` operates as a non-blocking background service. It utilizes the `on_expire` callback in NFStream to analyze flows only after they conclude or timeout, ensuring minimal impact on network latency.