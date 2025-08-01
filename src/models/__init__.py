"""
Prism Document Deduplication Service - Data Models

This module contains all data structures used throughout the system.
"""

from .api_models import (
    DocumentInput,
    AnalysisRequest,
    AnalysisResponse,
    APIResponse,
    TuningParameters,
    ModelConfig,
    ProcessingMode
)

from .processing_models import (
    TextSegment,
    CandidatePair,
    DuplicateResult,
    ValidationResult,
    MatchResult,
    ProcessingStats,
    ProcessingResult,
    ChunkingStrategy,
    RetrievalMethod,
    VerificationMethod,
    RetrievalConfig
)

__all__ = [
    # API Models
    "DocumentInput",
    "AnalysisRequest", 
    "AnalysisResponse",
    "APIResponse",
    "TuningParameters",
    "ModelConfig",
    "ProcessingMode",
    
    # Processing Models
    "TextSegment",
    "CandidatePair",
    "DuplicateResult",
    "ValidationResult",
    "MatchResult",
    "ProcessingStats",
    "ProcessingResult",
    "ChunkingStrategy",
    "RetrievalMethod",
    "VerificationMethod",
    "RetrievalConfig"
]
