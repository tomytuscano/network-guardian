#!/usr/bin/env python3
"""Dataset Generator for Network Traffic Classification.

Converts PCAP files into flow-based features using NFStream with
progress tracking, class balancing, and data validation.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from nfstream import NFStreamer
from tqdm import tqdm

from .config import load_config
from .constants import LABEL_MAP
from .features import FeatureExtractor


def process_pcap(pcap_path: Path, label: int, extractor: FeatureExtractor) -> list[dict]:
    """Process a single PCAP file and return flow records.

    Args:
        pcap_path: Path to PCAP file
        label: Numeric label for this traffic class
        extractor: FeatureExtractor instance

    Returns:
        List of feature dictionaries with labels
    """
    records = []

    try:
        streamer = NFStreamer(
            source=str(pcap_path),
            statistical_analysis=True,
            splt_analysis=10,  # First 10 packets for payload analysis
            n_dissections=0    # Disable deep inspection
        )

        for flow in streamer:
            record = extractor.extract_from_flow(flow)
            record['label'] = label
            records.append(record)

    except Exception as e:
        print(f"  Error processing {pcap_path.name}: {e}", file=sys.stderr)

    return records


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean the dataset.

    Args:
        df: Raw DataFrame

    Returns:
        Cleaned DataFrame
    """
    initial_count = len(df)

    # Replace infinite values with NaN
    df = df.replace([np.inf, -np.inf], np.nan)

    # Count NaN values per column
    nan_counts = df.isna().sum()
    high_nan_cols = nan_counts[nan_counts > len(df) * 0.5].index.tolist()

    if high_nan_cols:
        print(f"  Warning: Dropping columns with >50% NaN: {high_nan_cols}")
        df = df.drop(columns=high_nan_cols)

    # Fill remaining NaN with 0
    df = df.fillna(0)

    # Remove duplicate rows
    df = df.drop_duplicates()

    final_count = len(df)
    if final_count < initial_count:
        print(f"  Removed {initial_count - final_count} duplicate rows")

    return df


def balance_classes(df: pd.DataFrame, method: str = 'undersample') -> pd.DataFrame:
    """Balance classes in the dataset.

    Args:
        df: DataFrame with 'label' column
        method: 'undersample' or 'oversample'

    Returns:
        Balanced DataFrame
    """
    label_counts = df['label'].value_counts()
    print(f"\nOriginal class distribution:")
    for label, count in sorted(label_counts.items()):
        print(f"  Class {label}: {count}")

    if method == 'undersample':
        min_count = label_counts.min()
        balanced_dfs = []
        for label in label_counts.index:
            class_df = df[df['label'] == label]
            balanced_dfs.append(class_df.sample(n=min_count, random_state=42))
        df = pd.concat(balanced_dfs, ignore_index=True)

    elif method == 'oversample':
        max_count = label_counts.max()
        balanced_dfs = []
        for label in label_counts.index:
            class_df = df[df['label'] == label]
            if len(class_df) < max_count:
                # Sample with replacement to reach max_count
                oversampled = class_df.sample(n=max_count, replace=True, random_state=42)
                balanced_dfs.append(oversampled)
            else:
                balanced_dfs.append(class_df)
        df = pd.concat(balanced_dfs, ignore_index=True)

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"\nBalanced class distribution ({method}):")
    for label, count in sorted(df['label'].value_counts().items()):
        print(f"  Class {label}: {count}")

    return df


def generate_dataset(
    captures_dir: Path,
    output_path: Path,
    balance: str | None = None,
    checkpoint_interval: int = 1000
) -> pd.DataFrame | None:
    """Generate dataset from PCAP files.

    Args:
        captures_dir: Directory containing category subdirectories
        output_path: Output CSV path
        balance: Optional balancing method ('undersample' or 'oversample')
        checkpoint_interval: Save checkpoint every N flows

    Returns:
        Generated DataFrame or None on error
    """
    if not captures_dir.is_dir():
        print(f"Error: '{captures_dir}' directory not found.")
        print("Please create the following structure:")
        for category in LABEL_MAP:
            print(f"  {captures_dir}/{category}/  - {category.capitalize()} traffic PCAPs")
        return None

    extractor = FeatureExtractor()
    all_records = []
    checkpoint_path = output_path.with_suffix('.checkpoint.csv')

    # Collect all PCAP files first
    pcap_files = []
    for category, label in LABEL_MAP.items():
        category_dir = captures_dir / category
        if not category_dir.is_dir():
            print(f"Warning: '{category_dir}' not found, skipping...")
            continue

        files = list(category_dir.glob('*.pcap')) + \
                list(category_dir.glob('*.pcapng')) + \
                list(category_dir.glob('*.cap'))

        if not files:
            print(f"Warning: No PCAP files in '{category_dir}'")
            continue

        for f in files:
            pcap_files.append((f, label, category))

    if not pcap_files:
        print("Error: No PCAP files found in any category.")
        return None

    print(f"Found {len(pcap_files)} PCAP files to process")

    # Process with progress bar
    for pcap_path, label, category in tqdm(pcap_files, desc="Processing PCAPs"):
        records = process_pcap(pcap_path, label, extractor)
        all_records.extend(records)

        # Checkpoint save
        if len(all_records) >= checkpoint_interval and len(all_records) % checkpoint_interval < len(records):
            temp_df = pd.DataFrame(all_records)
            temp_df.to_csv(checkpoint_path, index=False)

    if not all_records:
        print("Error: No flows extracted. Check your PCAP files.")
        return None

    # Create DataFrame
    df = pd.DataFrame(all_records)

    # Validate data
    print("\nValidating data...")
    df = validate_data(df)

    # Balance if requested
    if balance:
        df = balance_classes(df, method=balance)

    # Save final dataset
    df.to_csv(output_path, index=False)

    # Remove checkpoint if exists
    if checkpoint_path.exists():
        checkpoint_path.unlink()

    print(f"\nDataset generated successfully!")
    print(f"  Total flows: {len(df)}")
    print(f"  Features: {len(df.columns) - 1}")
    print(f"  Output: {output_path}")

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Generate training dataset from PCAP files"
    )
    parser.add_argument(
        '-c', '--captures-dir',
        type=Path,
        default=Path('captures'),
        help='Directory containing category subdirectories (default: captures)'
    )
    parser.add_argument(
        '-o', '--output',
        type=Path,
        default=Path('training_data.csv'),
        help='Output CSV file path (default: training_data.csv)'
    )
    parser.add_argument(
        '-b', '--balance',
        choices=['undersample', 'oversample'],
        default=None,
        help='Class balancing method'
    )
    parser.add_argument(
        '--config',
        type=Path,
        help='Path to configuration file'
    )

    args = parser.parse_args()

    # Load config for defaults
    config = load_config(str(args.config) if args.config else None)

    # Use config defaults if args not specified
    captures_dir = args.captures_dir
    if captures_dir == Path('captures') and config.captures_dir:
        captures_dir = Path(config.captures_dir)

    output_path = args.output
    if output_path == Path('training_data.csv') and config.training_data_path:
        output_path = Path(config.training_data_path)

    generate_dataset(captures_dir, output_path, args.balance)


if __name__ == "__main__":
    main()
