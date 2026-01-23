# Grafana with pre-configured dashboards and plugins

FROM grafana/grafana:10.2.0

# Install plugins
RUN grafana-cli plugins install grafana-piechart-panel && \
    grafana-cli plugins install grafana-clock-panel && \
    grafana-cli plugins install grafana-simple-json-datasource

# Copy provisioning configuration
COPY provisioning/ /etc/grafana/provisioning/

# Set default environment
ENV GF_SECURITY_ADMIN_USER=admin
ENV GF_SECURITY_ADMIN_PASSWORD=admin
ENV GF_USERS_ALLOW_SIGN_UP=false

EXPOSE 3000
