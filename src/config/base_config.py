"""
Base Configuration for Prism Document Deduplication Service

This module contains the base configuration class and common settings.
"""

import os
from typing import Optional, Dict, Any
from abc import ABC, abstractmethod


class ConfigError(Exception):
    """Configuration-related error."""
    pass


class BaseConfig(ABC):
    """Base configuration class with common settings."""
    
    def __init__(self):
        """Initialize base configuration."""
        self.validate_required_env_vars()
    
    # Environment settings
    ENVIRONMENT: str = os.getenv("PRISM_ENV", "development")
    DEBUG: bool = os.getenv("PRISM_DEBUG", "False").lower() == "true"
    LOG_LEVEL: str = os.getenv("PRISM_LOG_LEVEL", "INFO")
    
    # Server settings  
    HOST: str = os.getenv("PRISM_HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PRISM_PORT", "8000"))
    WORKERS: int = int(os.getenv("PRISM_WORKERS", "1"))
    
    # API settings
    API_VERSION: str = "v2"
    REQUEST_TIMEOUT: int = int(os.getenv("PRISM_REQUEST_TIMEOUT", "300"))  # 5 minutes
    MAX_REQUEST_SIZE: int = int(os.getenv("PRISM_MAX_REQUEST_SIZE", "10485760"))  # 10MB
    
    # Processing defaults
    DEFAULT_CHUNK_SIZE: int = int(os.getenv("PRISM_DEFAULT_CHUNK_SIZE", "512"))
    DEFAULT_CHUNK_OVERLAP: int = int(os.getenv("PRISM_DEFAULT_CHUNK_OVERLAP", "128"))
    DEFAULT_ANN_TOP_K: int = int(os.getenv("PRISM_DEFAULT_ANN_TOP_K", "10"))
    DEFAULT_MATRIX_THRESHOLD: float = float(os.getenv("PRISM_DEFAULT_MATRIX_THRESHOLD", "0.75"))
    DEFAULT_RERANK_THRESHOLD: float = float(os.getenv("PRISM_DEFAULT_RERANK_THRESHOLD", "0.7"))
    
    # Fallback trigger defaults
    DEFAULT_RERANK_MIN_CANDIDATES: int = int(os.getenv("PRISM_DEFAULT_RERANK_MIN_CANDIDATES", "5"))
    DEFAULT_LLM_MIN_DUPLICATES: int = int(os.getenv("PRISM_DEFAULT_LLM_MIN_DUPLICATES", "1"))
    
    # External API defaults
    DEFAULT_MAX_RETRIES: int = int(os.getenv("PRISM_DEFAULT_MAX_RETRIES", "3"))
    DEFAULT_LLM_TIMEOUT: int = int(os.getenv("PRISM_DEFAULT_LLM_TIMEOUT", "60"))
    
    # Model defaults
    DEFAULT_OPENAI_MODEL: str = os.getenv("PRISM_DEFAULT_OPENAI_MODEL", "gpt-4")
    DEFAULT_EMBEDDING_MODEL: str = os.getenv("PRISM_DEFAULT_EMBEDDING_MODEL", "text-embedding-3-small")
    DEFAULT_RERANKER_MODEL: str = os.getenv("PRISM_DEFAULT_RERANKER_MODEL", "BAAI/bge-reranker-large")
    
    # Security settings
    ALLOWED_HOSTS: list = os.getenv("PRISM_ALLOWED_HOSTS", "*").split(",")
    CORS_ORIGINS: list = os.getenv("PRISM_CORS_ORIGINS", "*").split(",")
    
    # Monitoring settings
    ENABLE_METRICS: bool = os.getenv("PRISM_ENABLE_METRICS", "True").lower() == "true"
    METRICS_PORT: int = int(os.getenv("PRISM_METRICS_PORT", "8001"))
    HEALTH_CHECK_PATH: str = os.getenv("PRISM_HEALTH_CHECK_PATH", "/health")
    
    @abstractmethod
    def get_vector_store_config(self) -> Dict[str, Any]:
        """Get vector store configuration."""
        pass
    
    @abstractmethod
    def get_cache_config(self) -> Dict[str, Any]:
        """Get cache configuration."""
        pass
    
    def validate_required_env_vars(self) -> None:
        """Validate required environment variables."""
        # This base implementation doesn't require any env vars
        # Subclasses can override to add their requirements
        pass
    
    def get_tuning_parameters_defaults(self) -> Dict[str, Any]:
        """Get default tuning parameters."""
        return {
            "chunk_size": self.DEFAULT_CHUNK_SIZE,
            "chunk_overlap": self.DEFAULT_CHUNK_OVERLAP,
            "ann_top_k": self.DEFAULT_ANN_TOP_K,
            "matrix_similarity_threshold": self.DEFAULT_MATRIX_THRESHOLD,
            "rerank_threshold": self.DEFAULT_RERANK_THRESHOLD,
            "rerank_min_candidates": self.DEFAULT_RERANK_MIN_CANDIDATES,
            "llm_min_duplicates": self.DEFAULT_LLM_MIN_DUPLICATES,
            "max_retries": self.DEFAULT_MAX_RETRIES,
            "llm_timeout": self.DEFAULT_LLM_TIMEOUT
        }
    
    def get_model_defaults(self) -> Dict[str, str]:
        """Get default model configurations."""
        return {
            "openai_model": self.DEFAULT_OPENAI_MODEL,
            "embedding_model": self.DEFAULT_EMBEDDING_MODEL,
            "reranker_model": self.DEFAULT_RERANKER_MODEL
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            attr: getattr(self, attr)
            for attr in dir(self)
            if not attr.startswith('_') and not callable(getattr(self, attr))
        }


def get_config() -> BaseConfig:
    """Get configuration instance based on environment."""
    env = os.getenv("PRISM_ENV", "development").lower()
    
    if env == "development":
        from .development_config import DevelopmentConfig
        return DevelopmentConfig()
    elif env == "production":
        from .production_config import ProductionConfig
        return ProductionConfig()
    else:
        raise ConfigError(f"Unknown environment: {env}")


def validate_config(config: BaseConfig) -> None:
    """Validate configuration settings."""
    errors = []
    
    # Validate chunk settings
    if config.DEFAULT_CHUNK_OVERLAP >= config.DEFAULT_CHUNK_SIZE:
        errors.append("DEFAULT_CHUNK_OVERLAP must be less than DEFAULT_CHUNK_SIZE")
    
    # Validate thresholds
    if not 0 <= config.DEFAULT_MATRIX_THRESHOLD <= 1:
        errors.append("DEFAULT_MATRIX_THRESHOLD must be between 0 and 1")
        
    if not 0 <= config.DEFAULT_RERANK_THRESHOLD <= 1:
        errors.append("DEFAULT_RERANK_THRESHOLD must be between 0 and 1")
    
    # Validate positive integers
    if config.DEFAULT_ANN_TOP_K <= 0:
        errors.append("DEFAULT_ANN_TOP_K must be positive")
        
    if config.DEFAULT_RERANK_MIN_CANDIDATES <= 0:
        errors.append("DEFAULT_RERANK_MIN_CANDIDATES must be positive")
        
    if config.DEFAULT_LLM_MIN_DUPLICATES <= 0:
        errors.append("DEFAULT_LLM_MIN_DUPLICATES must be positive")
        
    if config.DEFAULT_MAX_RETRIES <= 0:
        errors.append("DEFAULT_MAX_RETRIES must be positive")
        
    if config.DEFAULT_LLM_TIMEOUT <= 0:
        errors.append("DEFAULT_LLM_TIMEOUT must be positive")
    
    if errors:
        raise ConfigError(f"Configuration validation failed: {'; '.join(errors)}")


# Configuration validation on import
_config = get_config()
validate_config(_config)
