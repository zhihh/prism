"""
Configuration Management for Prism Document Deduplication Service

This module handles all configuration settings and environment variables.
"""

from .base_config import (
    BaseConfig,
    get_config,
    ConfigError
)

from .development_config import DevelopmentConfig
from .production_config import ProductionConfig

__all__ = [
    "BaseConfig",
    "DevelopmentConfig", 
    "ProductionConfig",
    "get_config",
    "ConfigError"
]
