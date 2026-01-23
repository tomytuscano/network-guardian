##! Zeek Kafka Plugin Configuration
##! Streams conn.log events to Kafka for real-time ML processing

@load packages/zeek-kafka

module Kafka;

# Kafka broker configuration - will be replaced by entrypoint script
const kafka_broker = "KAFKA_BOOTSTRAP_PLACEHOLDER" &redef;

# Configure the Kafka writer
redef Kafka::logs_to_send = set(Conn::LOG);

redef Kafka::kafka_conf = table(
    ["metadata.broker.list"] = kafka_broker,
    ["client.id"] = "zeek-producer",
    ["batch.num.messages"] = "1000",
    ["queue.buffering.max.ms"] = "500",
    ["compression.codec"] = "snappy",
    ["request.required.acks"] = "1"
);

# Topic configuration
redef Kafka::topic_name = "zeek-conn-raw";

# Use JSON format for easier parsing in Spark
redef Kafka::json_timestamps = JSON::TS_EPOCH;

# Additional fields to include
redef Kafka::tag_json = T;

# Event handler to customize conn.log output
event zeek_init()
{
    Log::add_filter(Conn::LOG, [
        $name = "kafka-conn",
        $writer = Log::WRITER_KAFKAWRITER,
        $config = table(
            ["topic_name"] = "zeek-conn-raw"
        ),
        $include = set(
            "ts",
            "uid",
            "id.orig_h",
            "id.orig_p",
            "id.resp_h",
            "id.resp_p",
            "proto",
            "service",
            "duration",
            "orig_bytes",
            "resp_bytes",
            "conn_state",
            "local_orig",
            "local_resp",
            "missed_bytes",
            "history",
            "orig_pkts",
            "orig_ip_bytes",
            "resp_pkts",
            "resp_ip_bytes",
            "tunnel_parents"
        )
    ]);
}

# Ensure proper shutdown
event zeek_done()
{
    Log::flush(Conn::LOG);
}
