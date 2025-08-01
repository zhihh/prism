"""
Robust Strategy for Prism Document Deduplication Service

This module implements the robust processing strategy with maximum accuracy.
"""

from typing import List, Optional
from src.models.api_models import AnalysisRequest, ProcessingMode
from src.models.processing_models import ProcessingResult
from src.orchestration import IOrchestrationService, OrchestrationService, OrchestrationConfig
from src.core import (
    ChunkingService, RetrievalService, RerankingService,
    LLMService, VerificationService, MockEmbeddingService, InMemoryVectorStore
)
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class RobustStrategy:
    """
    Robust processing strategy optimized for maximum accuracy.
    
    Pipeline: Semantic Chunking → Retrieval → Advanced Reranking → LLM Analysis → Comprehensive Verification
    """
    
    def __init__(self):
        """Initialize robust strategy with comprehensive components."""
        # Initialize services with accuracy optimizations
        self.chunking_service = ChunkingService(
            chunk_size=512,
            chunk_overlap=128,
            enable_semantic_chunking=True,  # Use semantic chunking
            min_chunk_size=100,
            max_chunk_size=1024
        )
        
        # Initialize retrieval with higher-dimension embeddings
        embedding_service = MockEmbeddingService(dimension=768)  # Larger embeddings
        vector_store = InMemoryVectorStore()
        self.retrieval_service = RetrievalService(embedding_service, vector_store)
        
        # Use advanced reranking with all features
        self.reranking_service = RerankingService(
            enable_semantic_features=True,
            enable_lexical_features=True,
            enable_structural_features=True,
            semantic_weight=0.5,
            lexical_weight=0.3,
            structural_weight=0.2
        )
        
        # Use LLM service for semantic analysis
        self.llm_service = LLMService()
        
        # Use comprehensive verification
        self.verification_service = VerificationService(
            enable_statistical_validation=True,
            enable_consistency_checks=True,
            enable_confidence_calibration=True
        )
        
        # Initialize orchestration service
        self.orchestration = OrchestrationService(
            chunking_service=self.chunking_service,
            retrieval_service=self.retrieval_service,
            reranking_service=self.reranking_service,
            llm_service=self.llm_service,
            verification_service=self.verification_service
        )
        
        logger.info("Initialized robust strategy with comprehensive accuracy features")
    
    async def process(self, request: AnalysisRequest) -> ProcessingResult:
        """
        Process documents using robust strategy.
        
        Args:
            request: Analysis request
            
        Returns:
            Processing result
        """
        # Create robust configuration
        config = OrchestrationConfig(
            processing_mode=ProcessingMode.ROBUST,
            enable_chunking=True,
            enable_retrieval=True,
            enable_reranking=True,
            enable_llm_analysis=True,  # Enable LLM for accuracy
            enable_verification=True,
            enable_quality_checks=True,
            enable_parallel_processing=True,
            batch_size=32,
            min_similarity_threshold=0.6,  # Lower threshold for recall
            max_candidates_per_document=200,  # More candidates for accuracy
            max_processing_time=600.0  # Allow more time (10 minutes)
        )
        
        logger.info("Starting robust strategy processing")
        
        result = await self.orchestration.process_documents(request, config)
        
        logger.info(
            f"Robust strategy completed",
            extra={
                'success': result.success,
                'processing_time': result.processing_time,
                'duplicate_count': sum(1 for r in result.duplicate_results if r.is_duplicate)
            }
        )
        
        return result
