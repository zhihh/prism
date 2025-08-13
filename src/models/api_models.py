"""
API Data Models for Prism Document Deduplication Service

These models define the structure of API requests and responses.
"""

from typing import List, Optional, Dict, Any, Generic, TypeVar, Annotated
from pydantic import BaseModel, Field, field_validator
from enum import Enum

T = TypeVar('T')    # Generic type for APIResponse data, a type variable and a placeholder for any type


class ProcessingMode(str, Enum):
    """Available processing modes for the deduplication analysis."""
    DEFAULT = "default"
    FAST = "fast" 
    ROBUST = "robust"


class ModelConfig(BaseModel):
    """Configuration for external model services."""
    
    llm_model: str = Field(default="qwen-turbo", description="LLM model to use")
    llm_api_key: str = Field(default="sk-67c7e3fa56004c989290b101c4a603fd", description="API key for LLM services")
    llm_base_url: Optional[str] = Field(default=None, description="Optional custom OpenAI base URL")
    
    embedding_model: str = Field(default="text-embedding-v4", description="Embedding model to use")
    embedding_api_key: Optional[str] = Field(default=None, description="Separate embedding API key if needed")
    embedding_base_url: Optional[str] = Field(default=None, description="Optional custom embedding base URL")
    
    reranker_model: str = Field(default="Qwen/Qwen3-Reranker-0.6B", description="Reranker model to use")
    reranker_api_key: Optional[str] = Field(default=None, description="Reranker API key if using API service")
    reranker_base_url: Optional[str] = Field(default=None, description="Optional custom reranker base URL")


class TuningParameters(BaseModel):
    """Tuning parameters for algorithm behavior."""
    
    # Chunking parameters
    chunk_size: int = Field(default=512, description="Fixed-size chunk size in characters", ge=100, le=2048)
    chunk_overlap: int = Field(default=128, description="Overlap size between chunks", ge=0, le=512)
    
    # Retrieval parameters  
    similarity_threshold: float = Field(default=0.7, description="General similarity threshold", ge=0.0, le=1.0)
    ann_top_k: int = Field(default=10, description="Number of nearest neighbors for ANN recall", ge=1, le=50)
    matrix_similarity_threshold: float = Field(default=0.75, description="Similarity threshold for matrix recall", ge=0.0, le=1.0)
    
    # Reranking parameters
    rerank_threshold: float = Field(default=0.7, description="Reranker score threshold", ge=0.0, le=1.0)
    
    # Fallback triggers
    rerank_min_candidates: int = Field(default=5, description="Min candidates after rerank to avoid matrix fallback", ge=1)
    llm_min_duplicates: int = Field(default=1, description="Min duplicates after LLM to avoid direct analysis", ge=1)
    
    # API settings
    max_retries: int = Field(default=3, description="Max retries for external API calls", ge=1, le=10)
    llm_timeout: int = Field(default=60, description="LLM API timeout in seconds", ge=10, le=300)
    
    @field_validator('chunk_overlap')
    @classmethod
    def overlap_must_be_less_than_chunk_size(cls, v, info):
        """Validate that chunk overlap is less than chunk size."""
        if info.data and 'chunk_size' in info.data and v >= info.data['chunk_size']:    # info means the context of the validation and info.data is the whole model data
            raise ValueError('chunk_overlap must be less than chunk_size')
        return v


class DocumentInput(BaseModel):
    """Input document for deduplication analysis."""
    
    documentId: str = Field(description="Unique identifier for the document")
    page: Optional[int] = Field(default=None, description="Page number if applicable", ge=1)
    content: str = Field(description="Text content of the document", min_length=1)
    
    @field_validator('documentId')
    @classmethod
    def document_id_must_not_be_empty(cls, v):
        """Validate document ID is not empty."""
        if not v or not v.strip():
            raise ValueError('documentId cannot be empty')
        return v.strip()    # the return value is assigned to the field
    
    @field_validator('content')
    @classmethod
    def content_must_not_be_empty(cls, v):
        """Validate content is not empty."""
        if not v or not v.strip():
            raise ValueError('content cannot be empty')
        return v


class AnalysisRequest(BaseModel):
    """Request body for document deduplication analysis."""
    
    processing_mode: ProcessingMode = Field(default=ProcessingMode.DEFAULT, description="Processing mode for the analysis")
    config: ModelConfig = Field(description="Model configuration and API keys")
    tuning_parameters: Optional[TuningParameters] = Field(
        default=None, 
        description="Optional tuning parameters (defaults will be used if not provided)"
    )
    documents: List[DocumentInput] = Field(    
        description="List of documents to analyze for duplicates",
        min_length=2,
        max_length=100
    )
    
    @field_validator('documents')   # specify that this method is a field validator for the 'documents' field
    @classmethod    # declare as class method to access class-level data
    def documents_must_have_unique_ids(cls, v):     # v is the value of the 'documents' field, `DocumentInput` instances here
        """Validate all document IDs are unique."""
        doc_ids = [doc.documentId for doc in v]
        if len(doc_ids) != len(set(doc_ids)):
            raise ValueError('All document IDs must be unique')
        return v


class DuplicateOutput(BaseModel):
    """A confirmed duplicate pair in the final output."""
    
    documentId1: str = Field(description="ID of first document")
    page1: Optional[int] = Field(description="Page number of first content")
    content1: str = Field(description="Duplicate content from first document")
    
    documentId2: str = Field(description="ID of second document")  
    page2: Optional[int] = Field(description="Page number of second content")
    content2: str = Field(description="Duplicate content from second document")
    
    reason: str = Field(description="LLM-generated explanation for the duplication")
    score: float = Field(description="Duplication confidence score (0.0-1.0)", ge=0.0, le=1.0)


class PerformanceMetrics(BaseModel):
    """Performance metrics for the analysis."""
    
    total_processing_time: float = Field(description="Total processing time in seconds")
    chunking_time: Optional[float] = Field(default=None, description="Time spent on chunking")
    retrieval_time: Optional[float] = Field(default=None, description="Time spent on retrieval")
    reranking_time: Optional[float] = Field(default=None, description="Time spent on reranking")
    llm_time: Optional[float] = Field(default=None, description="Time spent on LLM verification")
    verification_time: Optional[float] = Field(default=None, description="Time spent on provenance verification")
    
    chunks_generated: Optional[int] = Field(default=None, description="Total number of chunks generated")
    candidates_retrieved: Optional[int] = Field(default=None, description="Number of candidate pairs retrieved")
    candidates_after_rerank: Optional[int] = Field(default=None, description="Number of candidates after reranking")
    final_duplicates: int = Field(description="Number of confirmed duplicates")
    
    token_usage: Optional[Dict[str, int]] = Field(default=None, description="Token usage breakdown")


class AnalysisResponse(BaseModel):
    """Response containing the deduplication analysis results."""
    
    success: bool = Field(description="Whether the analysis completed successfully")
    message: str = Field(description="Status message or error description")
    request_id: Optional[str] = Field(description="Unique request identifier for tracking")
    
    data: List[DuplicateOutput] = Field(
        default_factory=list,   # default_factory is used to create an empty list
        description="List of confirmed duplicate pairs"
    )
    
    performance: Optional[PerformanceMetrics] = Field(
        description="Performance metrics for the analysis"
    )
    
    strategy_used: Optional[str] = Field(description="Strategy that was actually executed")
    fallbacks_triggered: List[str] = Field(
        default_factory=list,
        description="List of fallback mechanisms that were triggered"
    )


class APIResponse(BaseModel, Generic[T]):
    """Generic API response wrapper."""
    
    success: bool = Field(description="Whether the request was successful")
    message: str = Field(description="Response message")
    processing_time: float = Field(description="Total processing time in seconds")
    data: Optional[T] = Field(default=None, description="Response data")    # 
    error_code: Optional[str] = Field(default=None, description="Error code if applicable")
    
    
class HealthCheckResponse(BaseModel):
    """Health check response."""
    
    status: str = Field(description="Service status")
    version: str = Field(description="Service version") 
    timestamp: str = Field(description="Check timestamp")
    dependencies: Dict[str, str] = Field(description="Status of external dependencies")
