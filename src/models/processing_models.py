"""
Processing Data Models for Prism Document Deduplication Service

These models define the internal data structures used during processing.
"""

from typing import List, Optional, Dict, Any, Tuple, TYPE_CHECKING
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timezone

if TYPE_CHECKING:   
    from src.models.api_models import ProcessingMode

# TYPE_CHECKING is always `False` at runtime, and when a type checker (like mypy) analyzes the code, it treates TYPE_CHECKING as `True`.
# Just for type checking, not for runtime use.

class ChunkingStrategy(Enum):
    """Strategy used for chunking documents."""
    SEMANTIC = "semantic"
    FIXED_SIZE = "fixed_size"


class RetrievalMethod(str, Enum):
    """Available retrieval methods."""
    ANN = "ann"  # Approximate Nearest Neighbor
    MATRIX = "matrix"  # Precision matrix calculation
    HYBRID = "hybrid"  # Combination of methods


class VerificationMethod(str, Enum):
    """Available verification methods."""
    EXACT_MATCH = "exact_match"
    FUZZY_MATCH = "fuzzy_match"
    SEMANTIC_MATCH = "semantic_match"


@dataclass
class TextSegment:
    """A text segment generated from document chunking."""
    
    # Required fields first
    id: str
    documentId: str
    chunk_id: int
    content: str
    
    # Optional fields with defaults
    page: Optional[int] = None
    embedding: Optional[List[float]] = None
    start_char: Optional[int] = None    # start_char means the starting character index in the original document
    end_char: Optional[int] = None
    chunking_strategy: Optional[ChunkingStrategy] = None
    
    def __post_init__(self):    # __post_init__ is called after the dataclass is initialized
        """Generate ID if not provided."""
        if not self.id:
            page_suffix = f"_page_{self.page}" if self.page else ""
            self.id = f"{self.documentId}{page_suffix}_chunk_{self.chunk_id}"
    
    def calculate_hash(self) -> str:
        """Calculate content hash for caching and deduplication."""
        import hashlib
        content_hash = hashlib.md5(self.content.encode('utf-8')).hexdigest()    # hexdigest is a substring of the hash
        # Use first 8 characters for brevity
        return f"{self.documentId}_{content_hash[:8]}"  # e.g. "doc123_1a2b3c4d"


@dataclass
class CandidatePair:
    """A candidate pair of potentially duplicate text segments."""
    
    # Required fields
    segment1: TextSegment
    segment2: TextSegment
    similarity_score: float
    retrieval_method: RetrievalMethod
    
    # Optional fields
    rerank_score: Optional[float] = None
    rerank_timestamp: Optional[str] = None
    llm_verified: Optional[bool] = None
    llm_score: Optional[float] = None
    llm_reason: Optional[str] = None
    
    def calculate_similarity(self) -> float:
        """Calculate similarity between the two segments."""
        if self.segment1.embedding and self.segment2.embedding:
            # 💡 to be optimized
            try:
                import numpy as np
                vec1 = np.array(self.segment1.embedding)
                vec2 = np.array(self.segment2.embedding)
                
                # Cosine similarity
                dot_product = np.dot(vec1, vec2)
                magnitude1 = np.linalg.norm(vec1)
                magnitude2 = np.linalg.norm(vec2)
                
                if magnitude1 == 0 or magnitude2 == 0:
                    return 0.0
                
                return float(dot_product / (magnitude1 * magnitude2))
            except ImportError:
                # Fallback if numpy not available
                pass
        return self.similarity_score
    
    def to_duplicate_result(self) -> 'DuplicateResult':
        """Convert to final duplicate result."""
        from datetime import datetime
        
        return DuplicateResult(
            segment1_id=self.segment1.id,
            segment2_id=self.segment2.id,
            is_duplicate=True,  # Assume true if converting to result
            confidence_score=self.llm_score or self.rerank_score or self.similarity_score,
            similarity_score=self.similarity_score,
            detection_timestamp=datetime.now(timezone.utc).isoformat(),
            verification_method="hybrid_pipeline",
            rerank_score=self.rerank_score,
            evidence=[
                f"Similarity: {self.similarity_score:.2f}",
                f"Method: {self.retrieval_method.value}"
            ] + ([f"Rerank: {self.rerank_score:.2f}"] if self.rerank_score else []),
            # Legacy compatibility fields
            documentId1=self.segment1.documentId,
            page1=self.segment1.page,
            content1=self.segment1.content,
            documentId2=self.segment2.documentId,
            page2=self.segment2.page,
            content2=self.segment2.content,
            score=self.llm_score or self.rerank_score or self.similarity_score,
            reason=self.llm_reason or "Content similarity detected"
        )


@dataclass
class DuplicateResult:
    """Final verified duplicate result."""
    
    # Required fields
    segment1_id: str
    segment2_id: str
    is_duplicate: bool
    confidence_score: float
    similarity_score: float
    detection_timestamp: str
    verification_method: str
    
    # Optional fields
    rerank_score: Optional[float] = None
    evidence: List[str] = field(default_factory=list)   # evidence means the reasons for duplication
    
    # Legacy compatibility fields
    documentId1: Optional[str] = field(default=None)
    content1: Optional[str] = field(default=None)
    documentId2: Optional[str] = field(default=None)
    content2: Optional[str] = field(default=None)
    score: Optional[float] = field(default=None)
    reason: Optional[str] = field(default=None)
    page1: Optional[int] = field(default=None)
    page2: Optional[int] = field(default=None)
    timestamp: Optional[str] = field(default=None)
    
    def __post_init__(self):
        """Set legacy fields for compatibility."""
        if not self.timestamp:
            self.timestamp = self.detection_timestamp
        if not self.score:
            self.score = self.similarity_score
        if not self.reason and self.evidence:
            self.reason = "; ".join(self.evidence[:3])  # Take first 3 evidence items
            self.timestamp = datetime.now(timezone.utc).isoformat()


@dataclass
class RetrievalConfig:
    """Configuration for candidate retrieval."""
    
    # Similarity thresholds
    similarity_threshold: float = 0.7
    
    # Result limits
    top_k: int = 10
    max_candidates: int = 100
    min_candidates: int = 5
    
    # Strategy settings
    min_segments_for_ann: int = 50  # Minimum segments to use ANN
    include_same_document: bool = False  # Include pairs from same document
    
    # Performance settings
    batch_size: int = 32
    timeout_seconds: float = 30.0


@dataclass
class ValidationResult:
    """Result of validation with flexible fields."""
    
    # Required fields
    is_valid: bool
    
    # Optional fields for different validation types
    chunk_count: int = 0
    avg_chunk_size: float = 0.0
    min_chunk_size: int = 0
    max_chunk_size: int = 0
    empty_chunks: int = 0
    
    # Additional fields for result validation
    result_count: int = 0
    duplicate_count: int = 0
    avg_confidence: float = 0.0
    min_confidence: float = 0.0
    max_confidence: float = 0.0
    
    # Quality tracking
    issues: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    
    def add_issue(self, issue: str) -> None:
        """Add a quality issue."""
        self.issues.append(issue)
        self.is_valid = False
    
    def add_warning(self, warning: str) -> None:
        """Add a quality warning."""
        self.warnings.append(warning)


@dataclass 
class MatchResult:
    """Result of content matching for provenance verification."""
    
    # Required fields
    found: bool
    match_type: VerificationMethod
    confidence: float
    
    # Optional fields
    original_content: Optional[str] = None
    matched_content: Optional[str] = None
    document_id: Optional[str] = None
    page: Optional[int] = None
    start_pos: Optional[int] = None
    end_pos: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "found": self.found,
            "match_type": self.match_type.value if self.match_type else None,
            "confidence": self.confidence,
            "original_content": self.original_content,
            "matched_content": self.matched_content,
            "document_id": self.document_id,
            "page": self.page,
            "start_pos": self.start_pos,
            "end_pos": self.end_pos
        }


@dataclass
class ProcessingStats:
    """Statistics for processing performance tracking."""
    
    # Required fields
    request_id: str
    start_time: str
    documents_count: int
    total_content_length: int
    
    # Optional fields with defaults
    end_time: Optional[str] = None
    chunks_generated: int = 0
    candidates_retrieved: int = 0
    candidates_after_rerank: int = 0
    llm_verifications: int = 0
    final_duplicates: int = 0
    chunking_time: float = 0.0
    retrieval_time: float = 0.0
    reranking_time: float = 0.0
    llm_time: float = 0.0
    verification_time: float = 0.0
    token_usage: Dict[str, int] = field(default_factory=dict)
    api_calls: Dict[str, int] = field(default_factory=dict)
    fallbacks_triggered: List[str] = field(default_factory=list)
    errors_encountered: List[str] = field(default_factory=list)
    
    def get_total_time(self) -> float:
        """Calculate total processing time."""
        if self.end_time:
            from datetime import datetime
            start = datetime.fromisoformat(self.start_time.replace('Z', '+00:00'))
            end = datetime.fromisoformat(self.end_time.replace('Z', '+00:00'))
            return (end - start).total_seconds()
        return 0.0
    
    def add_fallback(self, fallback: str) -> None:
        """Record a fallback mechanism being triggered."""
        self.fallbacks_triggered.append(fallback)
    
    def add_error(self, error: str) -> None:
        """Record an error encountered during processing."""
        self.errors_encountered.append(error)


@dataclass 
class ProcessingResult:
    """Result of complete document processing pipeline."""
    
    # Request identification
    request_id: str
    processing_timestamp: str
    processing_time: float
    
    # Processing metrics
    document_count: int
    segment_count: int
    candidate_count: int
    
    # Results
    duplicate_results: List['DuplicateResult']
    processing_mode: 'ProcessingMode'
    
    # Status
    success: bool = True
    error_message: Optional[str] = None
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics."""
        duplicate_count = sum(1 for r in self.duplicate_results if r.is_duplicate)
        
        return {
            'request_id': self.request_id,
            'processing_time': self.processing_time,
            'document_count': self.document_count,
            'segment_count': self.segment_count,
            'candidate_count': self.candidate_count,
            'duplicate_count': duplicate_count,
            'duplicate_rate': duplicate_count / self.candidate_count if self.candidate_count > 0 else 0.0,
            'processing_mode': self.processing_mode.value,
            'success': self.success
        }
