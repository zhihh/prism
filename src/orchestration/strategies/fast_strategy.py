"""
Fast Strategy for Prism Document Deduplication Service

This module implements the fast processing strategy optimized for speed.
"""

from typing import List, Optional
from src.models.api_models import AnalysisRequest, ProcessingMode
from src.models.processing_models import ProcessingResult
from src.orchestration import IOrchestrationService, OrchestrationService, OrchestrationConfig
from src.core import (
    ChunkingService, RetrievalService, SimpleRerankingService,
    MockLLMService, MockEmbeddingService, InMemoryVectorStore
)
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class FastStrategy:
    """
    Fast processing strategy optimized for speed over accuracy.
    
    Pipeline: Chunking → Retrieval → Simple Verification (no reranking, no LLM)
    """
    
    def __init__(self):
        """Initialize fast strategy with optimized components."""
        # Initialize services with speed optimizations
        self.chunking_service = ChunkingService(
            chunk_size=256,  # Smaller chunks for faster processing
            enable_semantic_chunking=False  # Skip semantic chunking
        )
        
        # Initialize retrieval with mock services
        embedding_service = MockEmbeddingService(dimension=256)  # Smaller embeddings
        vector_store = InMemoryVectorStore()
        self.retrieval_service = RetrievalService(embedding_service, vector_store)
        
        # Use simple reranking (just sorts by similarity)
        self.reranking_service = SimpleRerankingService()
        
        # No LLM service for speed
        self.llm_service = None
        
        # No verification service - use simple threshold
        self.verification_service = None
        
        # Initialize orchestration service
        self.orchestration = OrchestrationService(
            chunking_service=self.chunking_service,
            retrieval_service=self.retrieval_service,
            reranking_service=self.reranking_service,
            llm_service=self.llm_service,
            verification_service=self.verification_service
        )
        
        logger.info("Initialized fast strategy with speed optimizations")
    
    async def process(self, request: AnalysisRequest) -> ProcessingResult:
        """
        Process documents using fast strategy.
        
        Args:
            request: Analysis request
            
        Returns:
            Processing result
        """
        # Create fast configuration
        config = OrchestrationConfig(
            processing_mode=ProcessingMode.FAST,
            enable_chunking=True,
            enable_retrieval=True,
            enable_reranking=False,  # Skip reranking for speed
            enable_llm_analysis=False,
            enable_verification=False,  # Use simple threshold verification
            enable_quality_checks=False,  # Skip quality checks
            enable_parallel_processing=True,
            batch_size=16,  # Smaller batches
            min_similarity_threshold=0.8,  # Higher threshold for speed
            max_candidates_per_document=50  # Fewer candidates
        )
        
        logger.info("Starting fast strategy processing")
        
        result = await self.orchestration.process_documents(request, config)
        
        logger.info(
            f"Fast strategy completed",
            extra={
                'success': result.success,
                'processing_time': result.processing_time,
                'duplicate_count': sum(1 for r in result.duplicate_results if r.is_duplicate)
            }
        )
        
        return result
