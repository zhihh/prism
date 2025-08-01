"""
Core services for Prism Document Deduplication Service

This module provides the core processing services for document deduplication.
"""

# Service interfaces
from src.core.chunking import IChunkingService, ChunkingService
from src.core.retrieval import IRetrievalService, RetrievalService, IEmbeddingService, IVectorStore
from src.core.retrieval import MockEmbeddingService, InMemoryVectorStore
from src.core.reranking import IRerankingService, RerankingService, SimpleRerankingService
from src.core.llm import ILLMService, LLMService, MockLLMService
from src.core.verification import IVerificationService, VerificationService, VerificationConfig

__all__ = [
    # Chunking services
    'IChunkingService',
    'ChunkingService',
    
    # Retrieval services
    'IRetrievalService',
    'RetrievalService',
    'IEmbeddingService',
    'IVectorStore',
    'MockEmbeddingService',
    'InMemoryVectorStore',
    
    # Reranking services
    'IRerankingService',
    'RerankingService',
    'SimpleRerankingService',
    
    # LLM services
    'ILLMService',
    'LLMService',
    'MockLLMService',
    
    # Verification services
    'IVerificationService',
    'VerificationService',
    'VerificationConfig'
]__all__ = [
    # Interfaces
    "IChunkingService",
    "IRetrievalService", 
    "IRerankingService",
    "ILLMService",
    "IVerificationService",
    
    # Implementations
    "ChunkingService",
    "RetrievalService",
    "RerankingService", 
    "LLMService",
    "VerificationService"
]
