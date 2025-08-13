"""
Orchestration layer for Prism Document Deduplication Service

This module provides the main orchestration logic and processing strategies.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from src.models.api_models import DocumentInput, AnalysisRequest, ProcessingMode
from src.models.processing_models import (
    TextSegment, CandidatePair, DuplicateResult, ValidationResult, 
    RetrievalConfig, ProcessingResult
)
from src.core import (
    IChunkingService, IRetrievalService, IRerankingService, 
    ILLMService, IVerificationService, VerificationConfig
)
from src.utils.time_utils import Timer, get_current_timestamp
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class OrchestrationConfig:
    """Configuration for orchestration process."""
    
    # Processing settings
    processing_mode: ProcessingMode = ProcessingMode.DEFAULT
    enable_chunking: bool = True
    enable_retrieval: bool = True
    enable_reranking: bool = True
    enable_llm_analysis: bool = False  # Disabled by default for performance
    enable_verification: bool = True
    
    # Quality settings
    min_similarity_threshold: float = 0.7
    max_candidates_per_document: int = 100
    enable_quality_checks: bool = True
    
    # Performance settings
    max_processing_time: float = 300.0  # 5 minutes
    enable_parallel_processing: bool = True
    batch_size: int = 32


class IOrchestrationService(ABC):
    """Interface for orchestration services."""
    
    @abstractmethod
    async def process_documents(
        self,
        request: AnalysisRequest,
        config: Optional[OrchestrationConfig] = None
    ) -> ProcessingResult:
        """
        Process documents through the complete deduplication pipeline.
        
        Args:
            request: Analysis request with documents and parameters
            config: Optional orchestration configuration
            
        Returns:
            Complete processing result
        """
        pass


class OrchestrationService(IOrchestrationService):
    """
    Main orchestration service that coordinates all processing steps.
    
    Manages the complete document deduplication pipeline from chunking to verification.
    """
    
    def __init__(
        self,
        chunking_service: IChunkingService,
        retrieval_service: IRetrievalService,
        reranking_service: IRerankingService,
        llm_service: Optional[ILLMService] = None,
        verification_service: Optional[IVerificationService] = None
    ):
        """
        Initialize orchestration service with required components.
        
        Args:
            chunking_service: Document chunking service
            retrieval_service: Candidate retrieval service
            reranking_service: Candidate reranking service
            llm_service: Optional LLM analysis service
            verification_service: Optional verification service
        """
        self.chunking_service = chunking_service
        self.retrieval_service = retrieval_service
        self.reranking_service = reranking_service
        self.llm_service = llm_service
        self.verification_service = verification_service
        
        logger.info(
            f"Initialized orchestration service with chunking={type(chunking_service).__name__}, "
            f"retrieval={type(retrieval_service).__name__}, reranking={type(reranking_service).__name__}, "
            f"llm={'enabled' if llm_service else 'disabled'}, "
            f"verification={'enabled' if verification_service else 'disabled'}"
        )
    
    async def process_documents(
        self,
        request: AnalysisRequest,
        config: Optional[OrchestrationConfig] = None
    ) -> ProcessingResult:
        """
        Process documents through complete pipeline.
        
        Args:
            request: Analysis request
            config: Optional configuration override
            
        Returns:
            Complete processing result
        """
        if config is None:
            config = self._create_default_config(request)
        
        processing_start = get_current_timestamp()
        
        with Timer() as total_timer:
            try:
                logger.info(
                    f"Starting document processing for {len(request.documents)} documents",
                    extra={
                        'document_count': len(request.documents),
                        'processing_mode': request.processing_mode.value,
                        'request_id': getattr(request, 'request_id', 'unknown')
                    }
                )
                
                # Step 1: Document Chunking
                segments = []
                if config.enable_chunking:
                    segments = await self._chunking_step(request, config)
                else:
                    # Create segments directly from documents
                    segments = self._create_segments_from_documents(request.documents)
                
                if not segments:
                    return self._create_empty_result(request, "No segments created from documents")
                
                # Step 2: Candidate Retrieval
                candidates = []
                if config.enable_retrieval and len(segments) >= 2:
                    candidates = await self._retrieval_step(segments, request, config)
                
                if not candidates:
                    return self._create_empty_result(request, "No candidate pairs found")
                
                # Step 3: Candidate Reranking
                if config.enable_reranking:
                    candidates = await self._reranking_step(candidates, request, config)
                
                # Step 4: LLM Analysis (optional)
                llm_results = {}
                if config.enable_llm_analysis and self.llm_service:
                    llm_results = await self._llm_analysis_step(candidates, request, config)
                
                # Step 5: Final Verification
                duplicate_results = []
                if config.enable_verification and self.verification_service:
                    duplicate_results = await self._verification_step(
                        candidates, request, config, llm_results
                    )
                else:
                    # Simple threshold-based verification
                    duplicate_results = self._simple_verification(candidates, config)
                
                # Create final result
                result = ProcessingResult(
                    request_id=getattr(request, 'request_id', 'unknown'),
                    processing_timestamp=processing_start,
                    processing_time=total_timer.elapsed_seconds,
                    document_count=len(request.documents),
                    segment_count=len(segments),
                    candidate_count=len(candidates),
                    duplicate_results=duplicate_results,
                    processing_mode=request.processing_mode,
                    success=True
                )
                
                # Validate result quality
                if config.enable_quality_checks:
                    validation = self._validate_processing_result(result, config)
                    if not validation.is_valid:
                        logger.warning(
                            f"Processing result quality issues: {validation.issues}",
                            extra={'validation_warnings': validation.warnings}
                        )
                
                logger.info(
                    f"Document processing completed successfully",
                    extra={
                        'total_time': total_timer.elapsed_seconds,
                        'segment_count': len(segments),
                        'candidate_count': len(candidates),
                        'duplicate_count': len([r for r in duplicate_results if r.is_duplicate]),
                        'success': True
                    }
                )
                
                return result
                
            except Exception as e:
                logger.error(
                    f"Document processing failed: {e}",
                    extra={
                        'error_type': type(e).__name__,
                        'processing_time': total_timer.elapsed_seconds
                    },
                    exc_info=True
                )
                
                return ProcessingResult(
                    request_id=getattr(request, 'request_id', 'unknown'),
                    processing_timestamp=processing_start,
                    processing_time=total_timer.elapsed_seconds,
                    document_count=len(request.documents),
                    segment_count=0,
                    candidate_count=0,
                    duplicate_results=[],
                    processing_mode=request.processing_mode,
                    success=False,
                    error_message=str(e)
                )
    
    async def _chunking_step(
        self,
        request: AnalysisRequest,
        config: OrchestrationConfig
    ) -> List[TextSegment]:
        """Execute chunking step."""
        with Timer() as timer:
            logger.info("Starting chunking step")
            
            # Apply tuning parameters if provided
            chunking_kwargs = {}
            if request.tuning_parameters:
                if hasattr(request.tuning_parameters, 'chunk_size'):
                    chunking_kwargs['chunk_size'] = request.tuning_parameters.chunk_size
                if hasattr(request.tuning_parameters, 'chunk_overlap'):
                    chunking_kwargs['chunk_overlap'] = request.tuning_parameters.chunk_overlap
            
            segments = self.chunking_service.chunk(request.documents, **chunking_kwargs)
            
            logger.info(
                f"Chunking completed: {len(segments)} segments created",
                extra={
                    'chunking_time': timer.elapsed_seconds,
                    'segment_count': len(segments),
                    'avg_segments_per_doc': len(segments) / len(request.documents) if request.documents else 0
                }
            )
            
            return segments
    
    async def _retrieval_step(
        self,
        segments: List[TextSegment],
        request: AnalysisRequest,
        config: OrchestrationConfig
    ) -> List[CandidatePair]:
        """Execute retrieval step."""
        with Timer() as timer:
            logger.info("Starting retrieval step")
            
            # Create retrieval config
            retrieval_config = RetrievalConfig(
                similarity_threshold=config.min_similarity_threshold,
                max_candidates=config.max_candidates_per_document,
                include_same_document=True  # Include for now
            )
            
            # Apply tuning parameters
            if request.tuning_parameters:
                if hasattr(request.tuning_parameters, 'similarity_threshold'):
                    retrieval_config.similarity_threshold = request.tuning_parameters.similarity_threshold
            
            candidates = await self.retrieval_service.retrieve_candidates(segments, retrieval_config)
            
            logger.info(
                f"Retrieval completed: {len(candidates)} candidates found",
                extra={
                    'retrieval_time': timer.elapsed_seconds,
                    'candidate_count': len(candidates)
                }
            )
            
            return candidates
    
    async def _reranking_step(
        self,
        candidates: List[CandidatePair],
        request: AnalysisRequest,
        config: OrchestrationConfig
    ) -> List[CandidatePair]:
        """Execute reranking step."""
        with Timer() as timer:
            logger.info("Starting reranking step")
            
            reranking_kwargs = {
                'timestamp': get_current_timestamp()
            }
            
            reranked_candidates = await self.reranking_service.rerank_candidates(
                candidates, **reranking_kwargs
            )
            
            logger.info(
                f"Reranking completed: {len(reranked_candidates)} candidates reranked",
                extra={
                    'reranking_time': timer.elapsed_seconds,
                    'candidate_count': len(reranked_candidates)
                }
            )
            
            return reranked_candidates
    
    async def _llm_analysis_step(
        self,
        candidates: List[CandidatePair],
        request: AnalysisRequest,
        config: OrchestrationConfig
    ) -> Dict[str, Any]:
        """Execute LLM analysis step."""
        with Timer() as timer:
            logger.info("Starting LLM analysis step")
            
            llm_results = {}
            
            # Limit LLM analysis to top candidates for performance
            top_candidates = candidates[:20]  # Analyze top 20 candidates
            
            for candidate in top_candidates:
                try:
                    candidate_key = f"{candidate.segment1.id}_{candidate.segment2.id}"
                    
                    context = {
                        'doc1_id': candidate.segment1.documentId,
                        'doc2_id': candidate.segment2.documentId,
                        'page1': candidate.segment1.page,
                        'page2': candidate.segment2.page
                    }
                    
                    if self.llm_service is not None:
                        result = await self.llm_service.analyze_similarity(
                            candidate.segment1.content,
                            candidate.segment2.content,
                            context
                        )
                        
                        llm_results[candidate_key] = result
                    
                except Exception as e:
                    candidate_key = f"{candidate.segment1.id}_{candidate.segment2.id}"
                    logger.warning(f"LLM analysis failed for candidate {candidate_key}: {e}")
            
            logger.info(
                f"LLM analysis completed: {len(llm_results)} analyses performed",
                extra={
                    'llm_time': timer.elapsed_seconds,
                    'analysis_count': len(llm_results)
                }
            )
            
            return llm_results
    
    async def _verification_step(
        self,
        candidates: List[CandidatePair],
        request: AnalysisRequest,
        config: OrchestrationConfig,
        llm_results: Dict[str, Any]
    ) -> List[DuplicateResult]:
        """Execute verification step."""
        with Timer() as timer:
            logger.info("Starting verification step")
            
            verification_config = VerificationConfig(
                similarity_threshold=config.min_similarity_threshold,
                enable_batch_processing=config.enable_parallel_processing,
                batch_size=config.batch_size
            )
            
            duplicate_results = []
            if self.verification_service is not None:
                duplicate_results = await self.verification_service.verify_candidates(
                    candidates, verification_config, llm_results=llm_results
                )
            
            logger.info(
                f"Verification completed: {len(duplicate_results)} results generated",
                extra={
                    'verification_time': timer.elapsed_seconds,
                    'result_count': len(duplicate_results),
                    'duplicate_count': sum(1 for r in duplicate_results if r.is_duplicate)
                }
            )
            
            return duplicate_results
    
    def _simple_verification(
        self,
        candidates: List[CandidatePair],
        config: OrchestrationConfig
    ) -> List[DuplicateResult]:
        """Simple threshold-based verification when verification service is not available."""
        results = []
        
        for candidate in candidates:
            # Use rerank score if available, otherwise similarity score
            score = candidate.rerank_score or candidate.similarity_score
            is_duplicate = score >= config.min_similarity_threshold
            
            result = DuplicateResult(
                segment1_id=candidate.segment1.id,
                segment2_id=candidate.segment2.id,
                is_duplicate=is_duplicate,
                confidence_score=min(1.0, score * 1.2),  # Simple confidence calculation
                similarity_score=candidate.similarity_score,
                rerank_score=candidate.rerank_score,
                evidence=[f"Similarity score: {score:.3f}", f"Threshold: {config.min_similarity_threshold}"],
                detection_timestamp=get_current_timestamp(),
                verification_method="simple_threshold",
                # Fill API response fields
                documentId1=candidate.segment1.documentId,
                content1=candidate.segment1.content,
                page1=candidate.segment1.page,
                documentId2=candidate.segment2.documentId,
                content2=candidate.segment2.content,
                page2=candidate.segment2.page
            )
            
            results.append(result)
        
        return results
    
    def _create_segments_from_documents(self, documents: List[DocumentInput]) -> List[TextSegment]:
        """Create text segments directly from documents without chunking."""
        segments = []
        
        for doc in documents:
            segment = TextSegment(
                id=f"{doc.documentId}_full",
                documentId=doc.documentId,
                chunk_id=0,
                content=doc.content,
                page=doc.page
            )
            segments.append(segment)
        
        return segments
    
    def _create_default_config(self, request: AnalysisRequest) -> OrchestrationConfig:
        """Create default configuration based on request parameters."""
        config = OrchestrationConfig()
        
        # Adjust config based on processing mode
        if request.processing_mode == ProcessingMode.FAST:
            config.enable_reranking = False
            config.enable_llm_analysis = False
            config.enable_parallel_processing = True
            config.max_candidates_per_document = 50
        elif request.processing_mode == ProcessingMode.ROBUST:
            config.enable_reranking = True
            config.enable_llm_analysis = True
            config.enable_quality_checks = True
            config.max_candidates_per_document = 200
        
        # Apply tuning parameters
        if request.tuning_parameters:
            if hasattr(request.tuning_parameters, 'similarity_threshold'):
                config.min_similarity_threshold = request.tuning_parameters.similarity_threshold
        
        return config
    
    def _create_empty_result(self, request: AnalysisRequest, reason: str) -> ProcessingResult:
        """Create empty result with explanation."""
        return ProcessingResult(
            request_id=getattr(request, 'request_id', 'unknown'),
            processing_timestamp=get_current_timestamp(),
            processing_time=0.0,
            document_count=len(request.documents),
            segment_count=0,
            candidate_count=0,
            duplicate_results=[],
            processing_mode=request.processing_mode,
            success=True,
            error_message=reason
        )
    
    def _validate_processing_result(
        self,
        result: ProcessingResult,
        config: OrchestrationConfig
    ) -> ValidationResult:
        """Validate the quality of processing result."""
        validation = ValidationResult(
            is_valid=True,
            result_count=len(result.duplicate_results),
            duplicate_count=sum(1 for r in result.duplicate_results if r.is_duplicate)
        )
        
        # Check processing time
        if result.processing_time > config.max_processing_time:
            validation.add_warning(f"Processing time exceeded limit: {result.processing_time:.1f}s > {config.max_processing_time}s")
        
        # Check duplicate rate
        if result.duplicate_results:
            duplicate_rate = sum(1 for r in result.duplicate_results if r.is_duplicate) / len(result.duplicate_results)
            if duplicate_rate > 0.8:
                validation.add_warning(f"High duplicate rate: {duplicate_rate:.2%}")
        
        # Check segment efficiency
        if result.segment_count > 0 and result.candidate_count == 0:
            validation.add_issue("No candidates found despite having segments")
        
        return validation
