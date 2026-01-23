#!/bin/bash
set -e

# Configure Zeek interface
INTERFACE=${ZEEK_INTERFACE:-eth0}
KAFKA_SERVERS=${KAFKA_BOOTSTRAP_SERVERS:-kafka:9092}

echo "Starting Zeek on interface: $INTERFACE"
echo "Kafka bootstrap servers: $KAFKA_SERVERS"

# Update kafka configuration with environment variables
sed -i "s|KAFKA_BOOTSTRAP_PLACEHOLDER|$KAFKA_SERVERS|g" /opt/zeek/share/zeek/site/kafka-plugin.zeek

# Check if we should read from a PCAP file instead of live interface
if [ -n "$ZEEK_PCAP_FILE" ] && [ -f "$ZEEK_PCAP_FILE" ]; then
    echo "Reading from PCAP file: $ZEEK_PCAP_FILE"
    exec zeek -r "$ZEEK_PCAP_FILE" /opt/zeek/share/zeek/site/local.zeek
else
    # Live capture mode
    exec zeek -i "$INTERFACE" /opt/zeek/share/zeek/site/local.zeek
fi
