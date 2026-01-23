FROM zeek/zeek:6.0

# Install Kafka plugin for Zeek
RUN apt-get update && apt-get install -y \
    cmake \
    librdkafka-dev \
    && rm -rf /var/lib/apt/lists/*

# Install zeek-kafka plugin
RUN zeek-pkg install zeek-kafka --force

# Create log directory
RUN mkdir -p /opt/zeek/logs

# Set working directory
WORKDIR /opt/zeek

# Copy configuration files
COPY local.zeek /opt/zeek/share/zeek/site/local.zeek
COPY kafka-plugin.zeek /opt/zeek/share/zeek/site/kafka-plugin.zeek

# Environment variables
ENV ZEEK_INTERFACE=eth0
ENV KAFKA_BOOTSTRAP_SERVERS=kafka:9092

# Entrypoint script
COPY docker-entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh

ENTRYPOINT ["/docker-entrypoint.sh"]
