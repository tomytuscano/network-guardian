"""Configuration loader with environment variable override support."""

import os
from pathlib import Path
from typing import Any

import yaml

from .constants import DEFAULT_CONFIG


class Config:
    """Configuration manager with hierarchy: defaults -> config.yaml -> env vars -> CLI args."""

    def __init__(self, config_path: str | None = None):
        self._config = dict(DEFAULT_CONFIG)
        self._config_path = config_path

        # Load from YAML if provided
        if config_path and Path(config_path).exists():
            self._load_yaml(config_path)

        # Apply environment variable overrides
        self._apply_env_overrides()

    def _load_yaml(self, path: str) -> None:
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            yaml_config = yaml.safe_load(f) or {}

        # Flatten nested config
        for key, value in yaml_config.items():
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    self._config[f"{key}_{sub_key}"] = sub_value
            else:
                self._config[key] = value

    def _apply_env_overrides(self) -> None:
        """Apply environment variable overrides with NTD_ prefix."""
        prefix = "NTD_"
        for key in self._config:
            env_key = f"{prefix}{key.upper()}"
            if env_key in os.environ:
                value = os.environ[env_key]
                # Type conversion based on default value type
                default_value = self._config[key]
                if isinstance(default_value, bool):
                    self._config[key] = value.lower() in ('true', '1', 'yes')
                elif isinstance(default_value, int):
                    self._config[key] = int(value)
                elif isinstance(default_value, float):
                    self._config[key] = float(value)
                else:
                    self._config[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value."""
        return self._config.get(key, default)

    def set(self, key: str, value: Any) -> None:
        """Set configuration value (for CLI overrides)."""
        self._config[key] = value

    def __getattr__(self, name: str) -> Any:
        """Allow attribute-style access to config values."""
        if name.startswith('_'):
            raise AttributeError(name)
        return self._config.get(name)

    def __repr__(self) -> str:
        return f"Config({self._config})"


def load_config(config_path: str | None = None) -> Config:
    """Load configuration from file and environment."""
    if config_path is None:
        # Try default locations
        for path in ['config/config.yaml', 'config.yaml', '/etc/network-guardian/config.yaml']:
            if Path(path).exists():
                config_path = path
                break

    return Config(config_path)
