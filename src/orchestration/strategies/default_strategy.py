"""
Default Strategy for Prism Document Deduplication Service

This module implements the default processing strategy with complete pipeline.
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


class DefaultStrategy:
    """
    Default processing strategy implementing the complete pipeline.
    
    Pipeline: Chunking → Retrieval → Reranking → LLM Analysis → Verification
    """
    
    def __init__(self):
        """Initialize default strategy with all components."""
        # Initialize services
        self.chunking_service = ChunkingService()
        
        # Initialize retrieval with mock embedding service for now
        embedding_service = MockEmbeddingService()
        vector_store = InMemoryVectorStore()
        self.retrieval_service = RetrievalService(embedding_service, vector_store)
        
        self.reranking_service = RerankingService()
        self.llm_service = LLMService()  # Will use mock by default
        self.verification_service = VerificationService()
        
        # Initialize orchestration service
        self.orchestration = OrchestrationService(
            chunking_service=self.chunking_service,
            retrieval_service=self.retrieval_service,
            reranking_service=self.reranking_service,
            llm_service=self.llm_service,
            verification_service=self.verification_service
        )
        
        logger.info("Initialized default strategy with complete pipeline")
    
    async def process(self, request: AnalysisRequest) -> ProcessingResult:
        """
        Process documents using default strategy.
        
        Args:
            request: Analysis request
            
        Returns:
            Processing result
        """
        # Create default configuration
        config = OrchestrationConfig(
            processing_mode=ProcessingMode.DEFAULT,
            enable_chunking=True,
            enable_retrieval=True,
            enable_reranking=True,
            enable_llm_analysis=False,  # Disabled by default for performance
            enable_verification=True,
            enable_quality_checks=True
        )
        
        logger.info("Starting default strategy processing")
        
        result = await self.orchestration.process_documents(request, config)
        
        logger.info(
            f"Default strategy completed",
            extra={
                'success': result.success,
                'processing_time': result.processing_time,
                'duplicate_count': sum(1 for r in result.duplicate_results if r.is_duplicate)
            }
        )
        
        return result
