"""
Utility Functions for Prism Document Deduplication Service

This module contains common utility functions used across the application.
"""

from .text_utils import (
    clean_text,
    calculate_text_hash,
    extract_sentences,
    normalize_whitespace,
    truncate_text
)

from .math_utils import (
    cosine_similarity,
    batch_cosine_similarity,
    normalize_vector,
    calculate_statistics
)

from .time_utils import (
    get_current_timestamp,
    format_timestamp,
    calculate_duration,
    Timer
)

from .validation_utils import (
    validate_document_input,
    validate_text_segment,
    validate_similarity_score,
    ValidationError
)

from .logging_utils import (
    setup_logging,
    get_logger,
    log_performance,
    create_request_id
)

__all__ = [
    # Text utilities
    "clean_text",
    "calculate_text_hash",
    "extract_sentences", 
    "normalize_whitespace",
    "truncate_text",
    
    # Math utilities
    "cosine_similarity",
    "batch_cosine_similarity",
    "normalize_vector",
    "calculate_statistics",
    
    # Time utilities
    "get_current_timestamp",
    "format_timestamp", 
    "calculate_duration",
    "Timer",
    
    # Validation utilities
    "validate_document_input",
    "validate_text_segment",
    "validate_similarity_score",
    "ValidationError",
    
    # Logging utilities
    "setup_logging",
    "get_logger",
    "log_performance",
    "create_request_id"
]
