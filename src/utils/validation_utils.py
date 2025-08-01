"""
Validation Utilities for Prism Document Deduplication Service

This module contains validation functions for data integrity and consistency.
"""

from typing import List, Any, Optional, Union, Dict, TYPE_CHECKING
import re
from src.models.api_models import DocumentInput, TuningParameters
from src.models.processing_models import TextSegment

if TYPE_CHECKING:
    from src.models.api_models import AnalysisRequest


class ValidationError(Exception):
    """Custom exception for validation errors."""
    
    def __init__(self, message: str, field: Optional[str] = None, value: Any = None):
        """
        Initialize validation error.
        
        Args:
            message: Error message
            field: Field name that failed validation
            value: Value that failed validation
        """
        self.field = field
        self.value = value
        super().__init__(message)


def validate_document_input(document: DocumentInput) -> bool:
    """
    Validate DocumentInput instance.
    
    Args:
        document: Document to validate
        
    Returns:
        True if valid
        
    Raises:
        ValidationError: If validation fails
        
    Example:
        >>> doc = DocumentInput(documentId="test", content="Hello world")
        >>> validate_document_input(doc)
        True
    """
    # Document ID validation
    if not document.documentId or not document.documentId.strip():
        raise ValidationError("Document ID cannot be empty", "documentId", document.documentId)
    
    # Check for invalid characters in document ID
    if not re.match(r'^[a-zA-Z0-9_\-\.]+$', document.documentId):
        raise ValidationError(
            "Document ID can only contain letters, numbers, underscore, hyphen, and dot",
            "documentId",
            document.documentId
        )
    
    # Content validation
    if not document.content or not document.content.strip():
        raise ValidationError("Document content cannot be empty", "content", document.content)
    
    # Content length validation
    if len(document.content) > 1000000:  # 1MB limit
        raise ValidationError(
            "Document content too large (max 1MB)",
            "content",
            f"Length: {len(document.content)}"
        )
    
    # Page number validation
    if document.page is not None and document.page < 1:
        raise ValidationError("Page number must be positive", "page", document.page)
    
    return True


def validate_text_segment(segment: TextSegment) -> bool:
    """
    Validate TextSegment instance.
    
    Args:
        segment: Text segment to validate
        
    Returns:
        True if valid
        
    Raises:
        ValidationError: If validation fails
    """
    # ID validation
    if not segment.id or not segment.id.strip():
        raise ValidationError("Segment ID cannot be empty", "id", segment.id)
    
    # Document ID validation
    if not segment.documentId or not segment.documentId.strip():
        raise ValidationError("Document ID cannot be empty", "documentId", segment.documentId)
    
    # Content validation
    if not segment.content or not segment.content.strip():
        raise ValidationError("Segment content cannot be empty", "content", segment.content)
    
    # Chunk ID validation
    if segment.chunk_id < 0:
        raise ValidationError("Chunk ID cannot be negative", "chunk_id", segment.chunk_id)
    
    # Page validation
    if segment.page is not None and segment.page < 1:
        raise ValidationError("Page number must be positive", "page", segment.page)
    
    # Embedding validation
    if segment.embedding is not None:
        if not isinstance(segment.embedding, list):
            raise ValidationError("Embedding must be a list", "embedding", type(segment.embedding))
        
        if len(segment.embedding) == 0:
            raise ValidationError("Embedding cannot be empty", "embedding", segment.embedding)
        
        if not all(isinstance(x, (int, float)) for x in segment.embedding):
            raise ValidationError("Embedding must contain only numbers", "embedding", segment.embedding)
    
    # Position validation
    if segment.start_char is not None and segment.end_char is not None:
        if segment.start_char < 0:
            raise ValidationError("Start position cannot be negative", "start_char", segment.start_char)
        
        if segment.end_char <= segment.start_char:
            raise ValidationError(
                "End position must be greater than start position",
                "end_char",
                f"start: {segment.start_char}, end: {segment.end_char}"
            )
    
    return True


def validate_similarity_score(score: float, field_name: str = "score") -> bool:
    """
    Validate similarity score.
    
    Args:
        score: Similarity score to validate
        field_name: Name of the field for error reporting
        
    Returns:
        True if valid
        
    Raises:
        ValidationError: If validation fails
    """
    if not isinstance(score, (int, float)):
        raise ValidationError(f"{field_name} must be a number", field_name, score)
    
    if score < 0.0 or score > 1.0:
        raise ValidationError(f"{field_name} must be between 0.0 and 1.0", field_name, score)
    
    return True


def validate_tuning_parameters(params: TuningParameters) -> bool:
    """
    Validate TuningParameters instance.
    
    Args:
        params: Tuning parameters to validate
        
    Returns:
        True if valid
        
    Raises:
        ValidationError: If validation fails
    """
    # Chunk size validation
    if params.chunk_size <= 0:
        raise ValidationError("Chunk size must be positive", "chunk_size", params.chunk_size)
    
    if params.chunk_size > 4096:
        raise ValidationError("Chunk size too large (max 4096)", "chunk_size", params.chunk_size)
    
    # Chunk overlap validation
    if params.chunk_overlap < 0:
        raise ValidationError("Chunk overlap cannot be negative", "chunk_overlap", params.chunk_overlap)
    
    if params.chunk_overlap >= params.chunk_size:
        raise ValidationError(
            "Chunk overlap must be less than chunk size",
            "chunk_overlap",
            f"overlap: {params.chunk_overlap}, size: {params.chunk_size}"
        )
    
    # ANN top-k validation
    if params.ann_top_k <= 0:
        raise ValidationError("ANN top-k must be positive", "ann_top_k", params.ann_top_k)
    
    if params.ann_top_k > 100:
        raise ValidationError("ANN top-k too large (max 100)", "ann_top_k", params.ann_top_k)
    
    # Threshold validations
    validate_similarity_score(params.matrix_similarity_threshold, "matrix_similarity_threshold")
    validate_similarity_score(params.rerank_threshold, "rerank_threshold")
    
    # Min candidates validation
    if params.rerank_min_candidates <= 0:
        raise ValidationError(
            "Rerank min candidates must be positive",
            "rerank_min_candidates",
            params.rerank_min_candidates
        )
    
    if params.llm_min_duplicates <= 0:
        raise ValidationError(
            "LLM min duplicates must be positive",
            "llm_min_duplicates",
            params.llm_min_duplicates
        )
    
    # Retry and timeout validation
    if params.max_retries <= 0:
        raise ValidationError("Max retries must be positive", "max_retries", params.max_retries)
    
    if params.max_retries > 10:
        raise ValidationError("Max retries too large (max 10)", "max_retries", params.max_retries)
    
    if params.llm_timeout <= 0:
        raise ValidationError("LLM timeout must be positive", "llm_timeout", params.llm_timeout)
    
    if params.llm_timeout > 600:  # 10 minutes
        raise ValidationError("LLM timeout too large (max 600s)", "llm_timeout", params.llm_timeout)
    
    return True


def validate_document_list(documents: List[DocumentInput]) -> bool:
    """
    Validate a list of documents.
    
    Args:
        documents: List of documents to validate
        
    Returns:
        True if valid
        
    Raises:
        ValidationError: If validation fails
    """
    if not documents:
        raise ValidationError("Document list cannot be empty", "documents", documents)
    
    if len(documents) > 100:  # Configurable limit
        raise ValidationError(
            "Too many documents (max 100)",
            "documents",
            f"Count: {len(documents)}"
        )
    
    # Check for duplicate document IDs
    doc_ids = [doc.documentId for doc in documents]
    duplicate_ids = [doc_id for doc_id in set(doc_ids) if doc_ids.count(doc_id) > 1]
    
    if duplicate_ids:
        raise ValidationError(
            f"Duplicate document IDs found: {duplicate_ids}",
            "documents",
            duplicate_ids
        )
    
    # Validate each document
    for i, document in enumerate(documents):
        try:
            validate_document_input(document)
        except ValidationError as e:
            raise ValidationError(
                f"Document {i} validation failed: {e}",
                f"documents[{i}]",
                document
            ) from e
    
    return True


def validate_api_key(api_key: str, service_name: str = "API") -> bool:
    """
    Validate API key format.
    
    Args:
        api_key: API key to validate
        service_name: Name of the service for error reporting
        
    Returns:
        True if valid
        
    Raises:
        ValidationError: If validation fails
    """
    if not api_key or not api_key.strip():
        raise ValidationError(f"{service_name} key cannot be empty", "api_key", api_key)
    
    # Basic format validation (adjust based on actual API key formats)
    if len(api_key.strip()) < 10:
        raise ValidationError(f"{service_name} key too short", "api_key", f"Length: {len(api_key)}")
    
    if len(api_key.strip()) > 200:
        raise ValidationError(f"{service_name} key too long", "api_key", f"Length: {len(api_key)}")
    
    return True


def validate_embedding_vector(embedding: List[float], expected_dimension: Optional[int] = None) -> bool:
    """
    Validate embedding vector.
    
    Args:
        embedding: Embedding vector to validate
        expected_dimension: Expected vector dimension
        
    Returns:
        True if valid
        
    Raises:
        ValidationError: If validation fails
    """
    if not isinstance(embedding, list):
        raise ValidationError("Embedding must be a list", "embedding", type(embedding))
    
    if len(embedding) == 0:
        raise ValidationError("Embedding cannot be empty", "embedding", embedding)
    
    if not all(isinstance(x, (int, float)) for x in embedding):
        raise ValidationError("Embedding must contain only numbers", "embedding", embedding)
    
    # Check for NaN or infinite values
    import math
    for i, value in enumerate(embedding):
        if math.isnan(value):
            raise ValidationError(f"Embedding contains NaN at index {i}", "embedding", value)
        
        if math.isinf(value):
            raise ValidationError(f"Embedding contains infinity at index {i}", "embedding", value)
    
    if expected_dimension is not None and len(embedding) != expected_dimension:
        raise ValidationError(
            f"Embedding dimension mismatch (expected {expected_dimension}, got {len(embedding)})",
            "embedding",
            f"Length: {len(embedding)}"
        )
    
    return True


def validate_processing_mode(mode: str) -> bool:
    """
    Validate processing mode.
    
    Args:
        mode: Processing mode to validate
        
    Returns:
        True if valid
        
    Raises:
        ValidationError: If validation fails
    """
    valid_modes = {"default", "fast", "robust"}
    
    if mode not in valid_modes:
        raise ValidationError(
            f"Invalid processing mode (valid: {valid_modes})",
            "mode",
            mode
        )
    
    return True


def validate_json_structure(data: Dict[str, Any], required_fields: List[str]) -> bool:
    """
    Validate JSON structure has required fields.
    
    Args:
        data: JSON data to validate
        required_fields: List of required field names
        
    Returns:
        True if valid
        
    Raises:
        ValidationError: If validation fails
    """
    if not isinstance(data, dict):
        raise ValidationError("Data must be a dictionary", "data", type(data))
    
    missing_fields = [field for field in required_fields if field not in data]
    
    if missing_fields:
        raise ValidationError(
            f"Missing required fields: {missing_fields}",
            "data",
            missing_fields
        )
    
    return True


def sanitize_text_input(text: str, max_length: Optional[int] = None) -> str:
    """
    Sanitize text input by removing dangerous characters.
    
    Args:
        text: Text to sanitize
        max_length: Maximum allowed length
        
    Returns:
        Sanitized text
        
    Raises:
        ValidationError: If text is too long
    """
    if max_length and len(text) > max_length:
        raise ValidationError(
            f"Text too long (max {max_length})",
            "text",
            f"Length: {len(text)}"
        )
    
    # Remove control characters except newlines and tabs
    sanitized = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)
    
    return sanitized.strip()


def validate_batch_size(batch_size: int, max_size: int = 100) -> bool:
    """
    Validate batch size parameter.
    
    Args:
        batch_size: Batch size to validate
        max_size: Maximum allowed batch size
        
    Returns:
        True if valid
        
    Raises:
        ValidationError: If validation fails
    """
    if batch_size <= 0:
        raise ValidationError("Batch size must be positive", "batch_size", batch_size)
    
    if batch_size > max_size:
        raise ValidationError(
            f"Batch size too large (max {max_size})",
            "batch_size",
            batch_size
        )
    
    return True


def validate_analysis_request(request: 'AnalysisRequest') -> bool:
    """
    Validate AnalysisRequest instance.
    
    Args:
        request: Analysis request to validate
        
    Returns:
        True if valid
        
    Raises:
        ValidationError: If validation fails
        
    Example:
        >>> from src.models.api_models import AnalysisRequest, DocumentInput
        >>> doc = DocumentInput(documentId="test", content="Hello world")
        >>> request = AnalysisRequest(documents=[doc])
        >>> validate_analysis_request(request)
        True
    """
    # Import here to avoid circular imports
    from src.models.api_models import AnalysisRequest
    
    if not isinstance(request, AnalysisRequest):
        raise ValidationError("Request must be an AnalysisRequest instance", "request", type(request))
    
    # Validate documents list
    if not request.documents:
        raise ValidationError("Documents list cannot be empty", "documents", request.documents)
    
    # Validate each document
    for i, document in enumerate(request.documents):
        try:
            validate_document_input(document)
        except ValidationError as e:
            raise ValidationError(f"Document {i} validation failed: {e}", f"documents[{i}]", document)
    
    # Validate processing mode if provided
    if hasattr(request, 'processing_mode') and request.processing_mode:
        validate_processing_mode(request.processing_mode.value if hasattr(request.processing_mode, 'value') else str(request.processing_mode))
    
    # Validate tuning parameters if provided
    if hasattr(request, 'tuning_parameters') and request.tuning_parameters:
        validate_tuning_parameters(request.tuning_parameters)
    
    return True
