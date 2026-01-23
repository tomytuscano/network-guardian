"""Feature transformation from Zeek conn.log to ML features.

Maps Zeek connection log fields to the feature schema expected by the
trained ML model, replicating the feature engineering from src/features.py.
"""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    IntegerType,
    LongType,
    DoubleType,
    BooleanType,
)


# Zeek conn.log schema for parsing JSON
ZEEK_CONN_SCHEMA = StructType([
    StructField("ts", DoubleType(), True),
    StructField("uid", StringType(), True),
    StructField("id.orig_h", StringType(), True),
    StructField("id.orig_p", IntegerType(), True),
    StructField("id.resp_h", StringType(), True),
    StructField("id.resp_p", IntegerType(), True),
    StructField("proto", StringType(), True),
    StructField("service", StringType(), True),
    StructField("duration", DoubleType(), True),
    StructField("orig_bytes", LongType(), True),
    StructField("resp_bytes", LongType(), True),
    StructField("conn_state", StringType(), True),
    StructField("local_orig", BooleanType(), True),
    StructField("local_resp", BooleanType(), True),
    StructField("missed_bytes", LongType(), True),
    StructField("history", StringType(), True),
    StructField("orig_pkts", LongType(), True),
    StructField("orig_ip_bytes", LongType(), True),
    StructField("resp_pkts", LongType(), True),
    StructField("resp_ip_bytes", LongType(), True),
])

# Protocol mapping: name -> number
PROTOCOL_MAP = {
    "tcp": 6,
    "udp": 17,
    "icmp": 1,
}


def transform_zeek_to_features(df: DataFrame) -> DataFrame:
    """Transform Zeek conn.log DataFrame to ML feature DataFrame.

    Args:
        df: DataFrame with parsed Zeek conn.log records

    Returns:
        DataFrame with extracted ML features matching the training schema
    """
    # Generate flow ID
    df = df.withColumn("flow_id", F.col("uid"))

    # Extract timestamp in milliseconds
    df = df.withColumn(
        "timestamp",
        (F.col("ts") * 1000).cast(LongType())
    )

    # Rename address columns
    df = df.withColumn("src_ip", F.col("`id.orig_h`"))
    df = df.withColumn("dst_ip", F.col("`id.resp_h`"))
    df = df.withColumn("src_port", F.col("`id.orig_p`"))
    df = df.withColumn("dst_port", F.col("`id.resp_p`"))

    # Map protocol name to number
    protocol_expr = F.when(F.col("proto") == "tcp", 6) \
        .when(F.col("proto") == "udp", 17) \
        .when(F.col("proto") == "icmp", 1) \
        .otherwise(0)
    df = df.withColumn("protocol", protocol_expr)

    # Duration in milliseconds (Zeek stores in seconds)
    df = df.withColumn(
        "bidirectional_duration_ms",
        F.coalesce(F.col("duration") * 1000, F.lit(0.0))
    )

    # Packet counts
    df = df.withColumn(
        "src2dst_packets",
        F.coalesce(F.col("orig_pkts"), F.lit(0)).cast(LongType())
    )
    df = df.withColumn(
        "dst2src_packets",
        F.coalesce(F.col("resp_pkts"), F.lit(0)).cast(LongType())
    )
    df = df.withColumn(
        "bidirectional_packets",
        F.col("src2dst_packets") + F.col("dst2src_packets")
    )

    # Byte counts
    df = df.withColumn(
        "src2dst_bytes",
        F.coalesce(F.col("orig_bytes"), F.lit(0)).cast(LongType())
    )
    df = df.withColumn(
        "dst2src_bytes",
        F.coalesce(F.col("resp_bytes"), F.lit(0)).cast(LongType())
    )
    df = df.withColumn(
        "bidirectional_bytes",
        F.col("src2dst_bytes") + F.col("dst2src_bytes")
    )

    # Engineered features: ratios
    df = df.withColumn(
        "byte_ratio",
        F.when(F.col("bidirectional_bytes") > 0,
               F.col("src2dst_bytes") / F.col("bidirectional_bytes"))
        .otherwise(0.5)
    )

    df = df.withColumn(
        "packet_ratio",
        F.when(F.col("bidirectional_packets") > 0,
               F.col("src2dst_packets") / F.col("bidirectional_packets"))
        .otherwise(0.5)
    )

    # Average packet size
    df = df.withColumn(
        "avg_packet_size",
        F.when(F.col("bidirectional_packets") > 0,
               F.col("bidirectional_bytes") / F.col("bidirectional_packets"))
        .otherwise(0.0)
    )

    # Throughput metrics
    df = df.withColumn(
        "bytes_per_second",
        F.when(F.col("bidirectional_duration_ms") > 0,
               (F.col("bidirectional_bytes") * 1000) / F.col("bidirectional_duration_ms"))
        .otherwise(0.0)
    )

    df = df.withColumn(
        "packets_per_second",
        F.when(F.col("bidirectional_duration_ms") > 0,
               (F.col("bidirectional_packets") * 1000) / F.col("bidirectional_duration_ms"))
        .otherwise(0.0)
    )

    # IP-level byte statistics (for packet size min/max/mean/stddev approximation)
    # Zeek provides orig_ip_bytes and resp_ip_bytes which include headers
    df = df.withColumn(
        "src2dst_ip_bytes",
        F.coalesce(F.col("orig_ip_bytes"), F.lit(0)).cast(LongType())
    )
    df = df.withColumn(
        "dst2src_ip_bytes",
        F.coalesce(F.col("resp_ip_bytes"), F.lit(0)).cast(LongType())
    )

    # Approximate packet size statistics (using average as proxy)
    df = df.withColumn(
        "src2dst_mean_ps",
        F.when(F.col("src2dst_packets") > 0,
               F.col("src2dst_ip_bytes") / F.col("src2dst_packets"))
        .otherwise(0.0)
    )
    df = df.withColumn(
        "dst2src_mean_ps",
        F.when(F.col("dst2src_packets") > 0,
               F.col("dst2src_ip_bytes") / F.col("dst2src_packets"))
        .otherwise(0.0)
    )

    # Set min/max to mean (Zeek doesn't provide per-packet stats without SPLT)
    df = df.withColumn("src2dst_min_ps", F.col("src2dst_mean_ps"))
    df = df.withColumn("src2dst_max_ps", F.col("src2dst_mean_ps"))
    df = df.withColumn("src2dst_stddev_ps", F.lit(0.0))

    df = df.withColumn("dst2src_min_ps", F.col("dst2src_mean_ps"))
    df = df.withColumn("dst2src_max_ps", F.col("dst2src_mean_ps"))
    df = df.withColumn("dst2src_stddev_ps", F.lit(0.0))

    # Payload size entropy (placeholder - would need packet-level data)
    df = df.withColumn("payload_size_entropy", F.lit(0.0))

    # Select final feature columns
    feature_columns = [
        "flow_id",
        "timestamp",
        "src_ip",
        "dst_ip",
        "src_port",
        "dst_port",
        "protocol",
        "bidirectional_duration_ms",
        "bidirectional_packets",
        "bidirectional_bytes",
        "src2dst_packets",
        "src2dst_bytes",
        "dst2src_packets",
        "dst2src_bytes",
        "byte_ratio",
        "packet_ratio",
        "avg_packet_size",
        "bytes_per_second",
        "packets_per_second",
        "src2dst_min_ps",
        "src2dst_max_ps",
        "src2dst_mean_ps",
        "src2dst_stddev_ps",
        "dst2src_min_ps",
        "dst2src_max_ps",
        "dst2src_mean_ps",
        "dst2src_stddev_ps",
        "payload_size_entropy",
    ]

    return df.select(feature_columns)


def get_model_feature_columns() -> list[str]:
    """Get the list of numeric feature columns used by the ML model.

    Returns:
        List of feature column names in the order expected by the model
    """
    return [
        "protocol",
        "bidirectional_duration_ms",
        "bidirectional_packets",
        "bidirectional_bytes",
        "src2dst_packets",
        "src2dst_bytes",
        "dst2src_packets",
        "dst2src_bytes",
        "byte_ratio",
        "packet_ratio",
        "avg_packet_size",
        "bytes_per_second",
        "packets_per_second",
        "src2dst_min_ps",
        "src2dst_max_ps",
        "src2dst_mean_ps",
        "src2dst_stddev_ps",
        "dst2src_min_ps",
        "dst2src_max_ps",
        "dst2src_mean_ps",
        "dst2src_stddev_ps",
        "payload_size_entropy",
    ]
