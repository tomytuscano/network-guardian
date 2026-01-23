-- Model Registry Database Schema
-- PostgreSQL initialization script

-- Enable required extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Models table - parent for all versions
CREATE TABLE IF NOT EXISTS models (
    id SERIAL PRIMARY KEY,
    name VARCHAR(255) NOT NULL UNIQUE,
    description TEXT,
    tags TEXT[] DEFAULT '{}',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Model versions table
CREATE TABLE IF NOT EXISTS model_versions (
    id SERIAL PRIMARY KEY,
    model_id INTEGER REFERENCES models(id) ON DELETE CASCADE,
    version VARCHAR(100) NOT NULL,
    model_path VARCHAR(500) NOT NULL,
    metrics JSONB DEFAULT '{}',
    hyperparameters JSONB DEFAULT '{}',
    training_data_info JSONB DEFAULT '{}',
    metadata JSONB DEFAULT '{}',
    is_active BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    activated_at TIMESTAMP WITH TIME ZONE,
    UNIQUE(model_id, version)
);

-- Legacy table for backwards compatibility with streaming/model_manager.py
-- This allows the simplified model_manager to work without full registry setup
CREATE TABLE IF NOT EXISTS model_versions_legacy (
    id SERIAL PRIMARY KEY,
    version VARCHAR(100) NOT NULL UNIQUE,
    model_path VARCHAR(500) NOT NULL,
    metrics JSONB DEFAULT '{}',
    metadata JSONB DEFAULT '{}',
    is_active BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    activated_at TIMESTAMP WITH TIME ZONE
);

-- View to unify both tables for model_manager.py
CREATE OR REPLACE VIEW model_versions_unified AS
SELECT
    id, version, model_path, metrics, metadata, is_active, created_at, activated_at
FROM model_versions_legacy
UNION ALL
SELECT
    v.id, v.version, v.model_path, v.metrics, v.metadata, v.is_active, v.created_at, v.activated_at
FROM model_versions v;

-- Model feedback for human-in-the-loop learning
CREATE TABLE IF NOT EXISTS model_feedback (
    id SERIAL PRIMARY KEY,
    feedback_id UUID DEFAULT uuid_generate_v4() UNIQUE,
    version_id INTEGER REFERENCES model_versions(id) ON DELETE SET NULL,
    flow_id VARCHAR(255) NOT NULL,
    original_prediction INTEGER NOT NULL,
    corrected_label INTEGER NOT NULL,
    is_correct BOOLEAN NOT NULL,
    confidence DOUBLE PRECISION,
    features JSONB NOT NULL,
    labeler_id VARCHAR(100),
    notes TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Training runs history
CREATE TABLE IF NOT EXISTS training_runs (
    id SERIAL PRIMARY KEY,
    model_id INTEGER REFERENCES models(id) ON DELETE CASCADE,
    version_id INTEGER REFERENCES model_versions(id) ON DELETE SET NULL,
    run_type VARCHAR(50) NOT NULL, -- 'initial', 'retrain', 'online_update'
    training_samples INTEGER,
    validation_samples INTEGER,
    metrics JSONB DEFAULT '{}',
    hyperparameters JSONB DEFAULT '{}',
    duration_seconds DOUBLE PRECISION,
    status VARCHAR(50) DEFAULT 'running', -- 'running', 'completed', 'failed'
    error_message TEXT,
    started_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    completed_at TIMESTAMP WITH TIME ZONE
);

-- Predictions log for analysis (optional, can be high volume)
CREATE TABLE IF NOT EXISTS prediction_log (
    id BIGSERIAL PRIMARY KEY,
    version_id INTEGER REFERENCES model_versions(id) ON DELETE SET NULL,
    flow_id VARCHAR(255) NOT NULL,
    src_ip INET,
    dst_ip INET,
    src_port INTEGER,
    dst_port INTEGER,
    predicted_label INTEGER NOT NULL,
    predicted_class VARCHAR(50) NOT NULL,
    confidence DOUBLE PRECISION NOT NULL,
    is_alert BOOLEAN DEFAULT FALSE,
    inference_latency_ms DOUBLE PRECISION,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Alerts log
CREATE TABLE IF NOT EXISTS alerts (
    id SERIAL PRIMARY KEY,
    flow_id VARCHAR(255) NOT NULL,
    alert_type VARCHAR(100) NOT NULL,
    predicted_class VARCHAR(50) NOT NULL,
    confidence DOUBLE PRECISION NOT NULL,
    src_ip INET,
    dst_ip INET,
    src_port INTEGER,
    dst_port INTEGER,
    details JSONB DEFAULT '{}',
    acknowledged BOOLEAN DEFAULT FALSE,
    acknowledged_by VARCHAR(100),
    acknowledged_at TIMESTAMP WITH TIME ZONE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Indexes for common queries
CREATE INDEX IF NOT EXISTS idx_model_versions_model_id ON model_versions(model_id);
CREATE INDEX IF NOT EXISTS idx_model_versions_active ON model_versions(is_active) WHERE is_active = TRUE;
CREATE INDEX IF NOT EXISTS idx_model_versions_created ON model_versions(created_at DESC);

CREATE INDEX IF NOT EXISTS idx_feedback_version ON model_feedback(version_id);
CREATE INDEX IF NOT EXISTS idx_feedback_created ON model_feedback(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_feedback_flow ON model_feedback(flow_id);

CREATE INDEX IF NOT EXISTS idx_training_runs_model ON training_runs(model_id);
CREATE INDEX IF NOT EXISTS idx_training_runs_status ON training_runs(status);

CREATE INDEX IF NOT EXISTS idx_prediction_log_created ON prediction_log(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_prediction_log_version ON prediction_log(version_id);
-- Partition prediction_log by month for better performance
-- (Would need to implement partitioning in production)

CREATE INDEX IF NOT EXISTS idx_alerts_created ON alerts(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_alerts_acknowledged ON alerts(acknowledged) WHERE acknowledged = FALSE;

-- Create default model entry for network traffic detection
INSERT INTO models (name, description, tags)
VALUES (
    'network_traffic_classifier',
    'Random Forest classifier for network traffic detection (VPN, Proxy, Torrent)',
    ARRAY['network', 'traffic', 'classification', 'random_forest']
)
ON CONFLICT (name) DO NOTHING;

-- Function to update updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Trigger for models table
DROP TRIGGER IF EXISTS models_updated_at ON models;
CREATE TRIGGER models_updated_at
    BEFORE UPDATE ON models
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at();

-- Function to log model activations
CREATE OR REPLACE FUNCTION log_model_activation()
RETURNS TRIGGER AS $$
BEGIN
    IF NEW.is_active = TRUE AND (OLD.is_active IS NULL OR OLD.is_active = FALSE) THEN
        NEW.activated_at = NOW();
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Trigger for activation logging
DROP TRIGGER IF EXISTS model_versions_activation ON model_versions;
CREATE TRIGGER model_versions_activation
    BEFORE UPDATE ON model_versions
    FOR EACH ROW
    EXECUTE FUNCTION log_model_activation();

-- Grant permissions (adjust as needed for your setup)
-- GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO registry;
-- GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO registry;
