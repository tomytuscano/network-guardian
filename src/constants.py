"""Shared constants for network traffic detection."""

# Label mapping - single source of truth
LABEL_MAP = {
    "normal": 0,
    "vpn": 1,
    "proxy": 2,
    "torrent": 3
}

# Reverse mapping for prediction display
LABEL_NAMES = {v: k.capitalize() for k, v in LABEL_MAP.items()}

# Features to exclude from training (prevent overfitting on network topology)
EXCLUDE_FEATURES = frozenset({
    # Identifiers
    'id', 'expiration_id',
    # Network addresses
    'src_ip', 'dst_ip',
    'src_mac', 'dst_mac',
    'src_port', 'dst_port',
    'src_oui', 'dst_oui',
    # Protocol identifiers
    'ip_version', 'vlan_id', 'tunnel_id',
    # Timestamps (absolute)
    'bidirectional_first_seen_ms', 'bidirectional_last_seen_ms',
    'src2dst_first_seen_ms', 'src2dst_last_seen_ms',
    'dst2src_first_seen_ms', 'dst2src_last_seen_ms',
    # DPI results (we want flow-based detection)
    'application_name', 'application_category_name',
    'application_is_guessed', 'application_confidence',
    'requested_server_name', 'client_fingerprint', 'server_fingerprint',
    'user_agent', 'content_type'
})

# Default configuration values
DEFAULT_CONFIG = {
    'interface': 'eth0',
    'confidence_threshold': 0.90,
    'log_file': 'logs/network_detections.log',
    'model_path': 'models/traffic_classifier.pkl',
    'captures_dir': 'captures',
    'training_data_path': 'training_data.csv',
    'stats_interval': 60,  # seconds
}
