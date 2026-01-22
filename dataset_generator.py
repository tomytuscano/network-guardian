#!/usr/bin/env python3
"""
Dataset Generator for Network Traffic Classification

Converts PCAP files from ./captures/{normal,vpn,proxy,torrent} folders
into flow-based features using NFStream.
"""

import os
import math
from collections import Counter
import pandas as pd
from nfstream import NFStreamer

# Label mapping
LABEL_MAP = {
    "normal": 0,
    "vpn": 1,
    "proxy": 2,
    "torrent": 3
}

# Features to exclude (prevent overfitting on network topology)
EXCLUDE_FEATURES = {
    'id', 'expiration_id',
    'src_ip', 'dst_ip',
    'src_mac', 'dst_mac',
    'src_port', 'dst_port',
    'src_oui', 'dst_oui',
    'ip_version', 'vlan_id',
    'tunnel_id', 'bidirectional_first_seen_ms', 'bidirectional_last_seen_ms',
    'src2dst_first_seen_ms', 'src2dst_last_seen_ms',
    'dst2src_first_seen_ms', 'dst2src_last_seen_ms',
    'application_name', 'application_category_name',
    'application_is_guessed', 'application_confidence',
    'requested_server_name', 'client_fingerprint', 'server_fingerprint',
    'user_agent', 'content_type'
}


def calculate_entropy(data: bytes) -> float:
    """Calculate Shannon Entropy of byte data."""
    if not data:
        return 0.0

    byte_counts = Counter(data)
    total = len(data)
    entropy = 0.0

    for count in byte_counts.values():
        if count > 0:
            prob = count / total
            entropy -= prob * math.log2(prob)

    return entropy


def process_pcap(pcap_path: str, label: int) -> list:
    """Process a single PCAP file and return flow records."""
    records = []

    try:
        streamer = NFStreamer(
            source=pcap_path,
            statistical_analysis=True,
            splt_analysis=10,  # First 10 packets for payload analysis
            n_dissections=0    # Disable deep inspection
        )

        for flow in streamer:
            record = {}

            # Extract all numeric features
            for attr in dir(flow):
                if attr.startswith('_') or attr in EXCLUDE_FEATURES:
                    continue

                value = getattr(flow, attr)

                # Only include numeric features
                if isinstance(value, (int, float)):
                    record[attr] = value

            # Calculate payload entropy from SPLT data if available
            if hasattr(flow, 'splt_ps') and flow.splt_ps:
                # Use packet sizes as proxy for entropy calculation
                # Higher variance in sizes often correlates with encrypted traffic
                sizes = [s for s in flow.splt_ps if s > 0]
                if sizes:
                    record['payload_size_entropy'] = calculate_entropy(bytes(sizes[:256]))

            # Add label
            record['label'] = label
            records.append(record)

    except Exception as e:
        print(f"  Error processing {pcap_path}: {e}")

    return records


def main():
    captures_dir = "./captures"

    if not os.path.isdir(captures_dir):
        print(f"Error: '{captures_dir}' directory not found.")
        print("Please create the following structure:")
        print("  ./captures/normal/  - Normal traffic PCAPs")
        print("  ./captures/vpn/     - VPN traffic PCAPs")
        print("  ./captures/proxy/   - Proxy traffic PCAPs")
        print("  ./captures/torrent/ - Torrent traffic PCAPs")
        return

    all_records = []

    # Process each traffic category
    for category, label in LABEL_MAP.items():
        category_dir = os.path.join(captures_dir, category)

        if not os.path.isdir(category_dir):
            print(f"Warning: '{category_dir}' not found, skipping...")
            continue

        pcap_files = [f for f in os.listdir(category_dir)
                      if f.endswith(('.pcap', '.pcapng', '.cap'))]

        if not pcap_files:
            print(f"Warning: No PCAP files in '{category_dir}'")
            continue

        print(f"Processing {category} traffic ({len(pcap_files)} files)...")

        for pcap_file in pcap_files:
            pcap_path = os.path.join(category_dir, pcap_file)
            records = process_pcap(pcap_path, label)
            all_records.extend(records)
            print(f"  {pcap_file}: {len(records)} flows extracted")

    if not all_records:
        print("Error: No flows extracted. Check your PCAP files.")
        return

    # Create DataFrame and save
    df = pd.DataFrame(all_records)

    # Fill NaN values with 0 (some features may not exist for all flows)
    df = df.fillna(0)

    # Save to CSV
    output_file = "training_data.csv"
    df.to_csv(output_file, index=False)

    print(f"\nDataset generated successfully!")
    print(f"  Total flows: {len(df)}")
    print(f"  Features: {len(df.columns) - 1}")
    print(f"  Output: {output_file}")
    print(f"\nLabel distribution:")
    for category, label in LABEL_MAP.items():
        count = len(df[df['label'] == label])
        print(f"  {category}: {count}")


if __name__ == "__main__":
    main()
