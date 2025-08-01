"""
Development Configuration for Prism Document Deduplication Service

Configuration settings optimized for development environment.
"""

import os
from typing import Dict, Any
from .base_config import BaseConfig


class DevelopmentConfig(BaseConfig):
    """Development-specific configuration."""
    
    def __init__(self):
        """Initialize development configuration."""
        super().__init__()
    
    # Override base settings for development
    DEBUG = True
    LOG_LEVEL = "DEBUG"
    
    # Development-specific vector store (ChromaDB)
    VECTOR_STORE_TYPE = "chromadb"
    VECTOR_STORE_PATH = os.getenv("PRISM_DEV_VECTOR_STORE_PATH", "./data/chromadb")
    VECTOR_STORE_COLLECTION = os.getenv("PRISM_DEV_COLLECTION", "prism_dev_collection")
    
    # Development cache (in-memory or local Redis)
    CACHE_TYPE = "memory"  # or "redis" if Redis is available
    CACHE_TTL = int(os.getenv("PRISM_DEV_CACHE_TTL", "3600"))  # 1 hour
    
    # Redis settings (if using Redis cache)
    REDIS_HOST = os.getenv("PRISM_DEV_REDIS_HOST", "localhost")
    REDIS_PORT = int(os.getenv("PRISM_DEV_REDIS_PORT", "6379"))
    REDIS_DB = int(os.getenv("PRISM_DEV_REDIS_DB", "0"))
    REDIS_PASSWORD = os.getenv("PRISM_DEV_REDIS_PASSWORD")
    
    # Development model settings
    ENABLE_MODEL_CACHING = True
    MODEL_CACHE_SIZE = 100  # Cache last 100 embeddings
    
    # Performance settings for development
    MAX_DOCUMENTS_PER_REQUEST = 50  # Lower limit for development
    BATCH_SIZE = 10  # Smaller batches for development
    
    def get_vector_store_config(self) -> Dict[str, Any]:
        """Get vector store configuration for development."""
        return {
            "type": self.VECTOR_STORE_TYPE,
            "path": self.VECTOR_STORE_PATH,
            "collection_name": self.VECTOR_STORE_COLLECTION,
            "persist_directory": self.VECTOR_STORE_PATH,
            "embedding_function": None  # Will be set at runtime
        }
    
    def get_cache_config(self) -> Dict[str, Any]:
        """Get cache configuration for development."""
        if self.CACHE_TYPE == "redis":
            return {
                "type": "redis",
                "host": self.REDIS_HOST,
                "port": self.REDIS_PORT,
                "db": self.REDIS_DB,
                "password": self.REDIS_PASSWORD,
                "ttl": self.CACHE_TTL
            }
        else:
            return {
                "type": "memory",
                "max_size": self.MODEL_CACHE_SIZE,
                "ttl": self.CACHE_TTL
            }
    
    def validate_required_env_vars(self) -> None:
        """Validate required environment variables for development."""
        # Development doesn't require any specific env vars
        # All have sensible defaults
        pass
