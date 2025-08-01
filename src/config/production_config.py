"""
Production Configuration for Prism Document Deduplication Service

Configuration settings optimized for production environment.
"""

import os
from typing import Dict, Any
from .base_config import BaseConfig, ConfigError


class ProductionConfig(BaseConfig):
    """Production-specific configuration."""
    
    def __init__(self):
        """Initialize production configuration."""
        super().__init__()
    
    # Override base settings for production
    DEBUG = False
    LOG_LEVEL = os.getenv("PRISM_PROD_LOG_LEVEL", "INFO")
    
    # Production vector store (Milvus)
    VECTOR_STORE_TYPE = "milvus"
    MILVUS_HOST = os.getenv("PRISM_MILVUS_HOST", "localhost")
    MILVUS_PORT = int(os.getenv("PRISM_MILVUS_PORT", "19530"))
    MILVUS_USERNAME = os.getenv("PRISM_MILVUS_USERNAME")
    MILVUS_PASSWORD = os.getenv("PRISM_MILVUS_PASSWORD")
    MILVUS_DATABASE = os.getenv("PRISM_MILVUS_DATABASE", "prism")
    MILVUS_COLLECTION = os.getenv("PRISM_MILVUS_COLLECTION", "document_segments")
    
    # Production cache (Redis Cluster)
    CACHE_TYPE = "redis"
    REDIS_CLUSTER_NODES = os.getenv("PRISM_REDIS_CLUSTER_NODES", "localhost:7000,localhost:7001,localhost:7002").split(",")
    REDIS_PASSWORD = os.getenv("PRISM_REDIS_PASSWORD")
    CACHE_TTL = int(os.getenv("PRISM_PROD_CACHE_TTL", "7200"))  # 2 hours
    
    # Production performance settings
    MAX_DOCUMENTS_PER_REQUEST = int(os.getenv("PRISM_MAX_DOCUMENTS", "100"))
    BATCH_SIZE = int(os.getenv("PRISM_BATCH_SIZE", "32"))
    WORKER_POOL_SIZE = int(os.getenv("PRISM_WORKER_POOL_SIZE", "4"))
    
    # Rate limiting
    RATE_LIMIT_REQUESTS = int(os.getenv("PRISM_RATE_LIMIT_REQUESTS", "100"))
    RATE_LIMIT_WINDOW = int(os.getenv("PRISM_RATE_LIMIT_WINDOW", "60"))  # seconds
    
    # Security settings
    API_KEY_REQUIRED = os.getenv("PRISM_API_KEY_REQUIRED", "True").lower() == "true"
    ALLOWED_HOSTS = os.getenv("PRISM_ALLOWED_HOSTS", "").split(",")
    CORS_ORIGINS = os.getenv("PRISM_CORS_ORIGINS", "").split(",")
    
    # SSL/TLS settings
    SSL_ENABLED = os.getenv("PRISM_SSL_ENABLED", "True").lower() == "true"
    SSL_CERT_PATH = os.getenv("PRISM_SSL_CERT_PATH")
    SSL_KEY_PATH = os.getenv("PRISM_SSL_KEY_PATH")
    
    # Monitoring and observability
    ENABLE_METRICS = True
    PROMETHEUS_ENABLED = os.getenv("PRISM_PROMETHEUS_ENABLED", "True").lower() == "true"
    JAEGER_ENABLED = os.getenv("PRISM_JAEGER_ENABLED", "True").lower() == "true"
    JAEGER_ENDPOINT = os.getenv("PRISM_JAEGER_ENDPOINT")
    
    # Alerting
    ALERT_WEBHOOK_URL = os.getenv("PRISM_ALERT_WEBHOOK_URL")
    ERROR_THRESHOLD = float(os.getenv("PRISM_ERROR_THRESHOLD", "0.05"))  # 5% error rate
    LATENCY_THRESHOLD = float(os.getenv("PRISM_LATENCY_THRESHOLD", "30.0"))  # 30 seconds
    
    def get_vector_store_config(self) -> Dict[str, Any]:
        """Get vector store configuration for production."""
        config = {
            "type": self.VECTOR_STORE_TYPE,
            "host": self.MILVUS_HOST,
            "port": self.MILVUS_PORT,
            "database": self.MILVUS_DATABASE,
            "collection_name": self.MILVUS_COLLECTION,
            "index_type": "IVF_FLAT",
            "metric_type": "COSINE",
            "nlist": 1024
        }
        
        if self.MILVUS_USERNAME:
            config["username"] = self.MILVUS_USERNAME
        if self.MILVUS_PASSWORD:
            config["password"] = self.MILVUS_PASSWORD
            
        return config
    
    def get_cache_config(self) -> Dict[str, Any]:
        """Get cache configuration for production."""
        return {
            "type": self.CACHE_TYPE,
            "cluster_nodes": self.REDIS_CLUSTER_NODES,
            "password": self.REDIS_PASSWORD,
            "ttl": self.CACHE_TTL,
            "max_connections": 20,
            "retry_on_timeout": True,
            "socket_keepalive": True,
            "socket_keepalive_options": {}
        }
    
    def validate_required_env_vars(self) -> None:
        """Validate required environment variables for production."""
        required_vars = []
        
        # Vector store requirements
        if not self.MILVUS_HOST:
            required_vars.append("PRISM_MILVUS_HOST")
        
        # Security requirements
        if self.API_KEY_REQUIRED and not os.getenv("PRISM_API_KEYS"):
            required_vars.append("PRISM_API_KEYS")
            
        if self.SSL_ENABLED:
            if not self.SSL_CERT_PATH:
                required_vars.append("PRISM_SSL_CERT_PATH")
            if not self.SSL_KEY_PATH:
                required_vars.append("PRISM_SSL_KEY_PATH")
        
        # Monitoring requirements
        if self.JAEGER_ENABLED and not self.JAEGER_ENDPOINT:
            required_vars.append("PRISM_JAEGER_ENDPOINT")
        
        if required_vars:
            raise ConfigError(
                f"Missing required environment variables for production: {', '.join(required_vars)}"
            )
    
    def get_security_config(self) -> Dict[str, Any]:
        """Get security configuration."""
        return {
            "api_key_required": self.API_KEY_REQUIRED,
            "allowed_hosts": self.ALLOWED_HOSTS,
            "cors_origins": self.CORS_ORIGINS,
            "ssl_enabled": self.SSL_ENABLED,
            "ssl_cert_path": self.SSL_CERT_PATH,
            "ssl_key_path": self.SSL_KEY_PATH,
            "rate_limit": {
                "requests": self.RATE_LIMIT_REQUESTS,
                "window": self.RATE_LIMIT_WINDOW
            }
        }
    
    def get_monitoring_config(self) -> Dict[str, Any]:
        """Get monitoring and observability configuration."""
        return {
            "metrics_enabled": self.ENABLE_METRICS,
            "prometheus_enabled": self.PROMETHEUS_ENABLED,
            "jaeger_enabled": self.JAEGER_ENABLED,
            "jaeger_endpoint": self.JAEGER_ENDPOINT,
            "alert_webhook": self.ALERT_WEBHOOK_URL,
            "thresholds": {
                "error_rate": self.ERROR_THRESHOLD,
                "latency": self.LATENCY_THRESHOLD
            }
        }
