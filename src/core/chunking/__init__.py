"""
Chunking Service for Prism Document Deduplication Service

This module provides document chunking functionality with adaptive strategies.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
import re
from src.models.api_models import DocumentInput
from src.models.processing_models import TextSegment, ValidationResult, ChunkingStrategy
from src.utils.text_utils import clean_text, normalize_whitespace
from src.utils.validation_utils import validate_document_input, validate_text_segment
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class IChunkingService(ABC):
    """Interface for document chunking services."""
    
    @abstractmethod
    def chunk(self, documents: List[DocumentInput], **kwargs) -> List[TextSegment]:
        """
        Chunk documents into text segments.
        
        Args:
            documents: List of documents to chunk
            **kwargs: Additional chunking parameters
            
        Returns:
            List of text segments
        """
        pass
    
    @abstractmethod
    def validate_chunks(self, chunks: List[TextSegment]) -> ValidationResult:
        """
        Validate the quality of chunks.
        
        Args:
            chunks: List of chunks to validate
            
        Returns:
            Validation result with quality metrics
        """
        pass


class ChunkingService(IChunkingService):
    """
    Concrete implementation of chunking service with adaptive strategies.
    
    Supports both semantic chunking and fixed-size chunking with fallback.
    """
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        enable_semantic_chunking: bool = True,
        min_chunk_size: int = 50,
        max_chunk_size: int = 2048
    ):
        """
        Initialize chunking service.
        
        Args:
            chunk_size: Default chunk size in characters
            chunk_overlap: Overlap size between chunks
            enable_semantic_chunking: Whether to try semantic chunking first
            min_chunk_size: Minimum allowed chunk size
            max_chunk_size: Maximum allowed chunk size
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.enable_semantic_chunking = enable_semantic_chunking
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        
        # Quality thresholds for fallback decision
        self.min_valid_chunks_ratio = 0.8  # 80% of chunks should be valid
        self.max_empty_chunks_ratio = 0.1   # Max 10% empty chunks
    
    def chunk(self, documents: List[DocumentInput], **kwargs) -> List[TextSegment]:
        """
        Chunk documents using adaptive strategy.
        
        Args:
            documents: List of documents to chunk
            **kwargs: Additional parameters (chunk_size, chunk_overlap, etc.)
            
        Returns:
            List of text segments
            
        Raises:
            ValueError: If documents are invalid
        """
        if not documents:
            raise ValueError("Documents list cannot be empty")
        
        # Override instance defaults with kwargs
        chunk_size = kwargs.get('chunk_size', self.chunk_size)
        chunk_overlap = kwargs.get('chunk_overlap', self.chunk_overlap)
        enable_semantic = kwargs.get('enable_semantic_chunking', self.enable_semantic_chunking)
        
        all_chunks = []
        
        for document in documents:
            # Validate document
            validate_document_input(document)
            
            # Clean and preprocess text
            cleaned_content = self._preprocess_text(document.content)
            
            if enable_semantic:
                # Try semantic chunking first
                try:
                    chunks = self._semantic_chunking(
                        document, cleaned_content, chunk_size, chunk_overlap
                    )
                    
                    # Validate semantic chunks
                    validation = self.validate_chunks(chunks)
                    
                    if validation.is_valid:
                        logger.info(
                            f"Semantic chunking successful for document {document.documentId}",
                            extra={'document_id': document.documentId, 'chunk_count': len(chunks)}
                        )
                        all_chunks.extend(chunks)
                        continue
                    else:
                        logger.warning(
                            f"Semantic chunking quality check failed for document {document.documentId}, "
                            f"falling back to fixed-size chunking. Issues: {validation.issues}"
                        )
                
                except Exception as e:
                    logger.warning(
                        f"Semantic chunking failed for document {document.documentId}: {e}, "
                        f"falling back to fixed-size chunking"
                    )
            
            # Use fixed-size chunking as fallback or primary strategy
            chunks = self._fixed_size_chunking(
                document, cleaned_content, chunk_size, chunk_overlap
            )
            
            logger.info(
                f"Fixed-size chunking completed for document {document.documentId}",
                extra={'document_id': document.documentId, 'chunk_count': len(chunks)}
            )
            
            all_chunks.extend(chunks)
        
        return all_chunks
    
    def validate_chunks(self, chunks: List[TextSegment]) -> ValidationResult:
        """
        Validate chunk quality.
        
        Args:
            chunks: List of chunks to validate
            
        Returns:
            Validation result with metrics and issues
        """
        if not chunks:
            return ValidationResult(
                is_valid=False,
                chunk_count=0,
                avg_chunk_size=0.0,
                min_chunk_size=0,
                max_chunk_size=0,
                empty_chunks=0,
                issues=["No chunks provided"]
            )
        
        # Calculate metrics
        chunk_sizes = [len(chunk.content) for chunk in chunks]
        empty_chunks = sum(1 for chunk in chunks if not chunk.content.strip())
        
        avg_chunk_size = sum(chunk_sizes) / len(chunk_sizes) if chunk_sizes else 0
        min_chunk_size = min(chunk_sizes) if chunk_sizes else 0
        max_chunk_size = max(chunk_sizes) if chunk_sizes else 0
        
        validation = ValidationResult(
            is_valid=True,
            chunk_count=len(chunks),
            avg_chunk_size=avg_chunk_size,
            min_chunk_size=min_chunk_size,
            max_chunk_size=max_chunk_size,
            empty_chunks=empty_chunks
        )
        
        # Check quality thresholds
        empty_ratio = empty_chunks / len(chunks) if chunks else 0
        if empty_ratio > self.max_empty_chunks_ratio:
            validation.add_issue(f"Too many empty chunks: {empty_ratio:.2%} > {self.max_empty_chunks_ratio:.2%}")
        
        # Check size distribution
        too_small_chunks = sum(1 for size in chunk_sizes if size < self.min_chunk_size)
        too_large_chunks = sum(1 for size in chunk_sizes if size > self.max_chunk_size)
        
        small_ratio = too_small_chunks / len(chunks) if chunks else 0
        large_ratio = too_large_chunks / len(chunks) if chunks else 0
        
        if small_ratio > (1 - self.min_valid_chunks_ratio):
            validation.add_issue(f"Too many small chunks: {small_ratio:.2%}")
        
        if large_ratio > 0.1:  # 10% threshold for large chunks
            validation.add_warning(f"Some chunks are very large: {large_ratio:.2%}")
        
        # Check for duplicate chunks
        chunk_contents = [chunk.content for chunk in chunks]
        unique_contents = set(chunk_contents)
        if len(unique_contents) < len(chunk_contents):
            duplicate_ratio = 1 - (len(unique_contents) / len(chunk_contents))
            validation.add_warning(f"Duplicate chunks detected: {duplicate_ratio:.2%}")
        
        return validation
    
    def _preprocess_text(self, text: str) -> str:
        """
        Preprocess text before chunking.
        
        Args:
            text: Raw text to preprocess
            
        Returns:
            Cleaned and normalized text
        """
        # Clean and normalize text
        cleaned = clean_text(text, remove_extra_whitespace=True)
        
        # Normalize whitespace while preserving paragraph breaks
        cleaned = normalize_whitespace(cleaned)
        
        return cleaned
    
    def _semantic_chunking(
        self,
        document: DocumentInput,
        text: str,
        chunk_size: int,
        chunk_overlap: int
    ) -> List[TextSegment]:
        """
        Perform semantic chunking based on natural text boundaries.
        
        Args:
            document: Source document
            text: Preprocessed text
            chunk_size: Target chunk size
            chunk_overlap: Overlap between chunks
            
        Returns:
            List of semantically chunked text segments
        """
        # Find natural breakpoints (sentences, paragraphs)
        sentences = self._split_into_sentences(text)
        paragraphs = self._group_sentences_into_paragraphs(sentences)
        
        chunks = []
        chunk_id = 0
        
        current_chunk = ""
        current_start = 0
        
        for paragraph in paragraphs:
            paragraph_text = " ".join(paragraph)
            
            # If adding this paragraph would exceed chunk size, finalize current chunk
            if current_chunk and len(current_chunk) + len(paragraph_text) > chunk_size:
                if current_chunk.strip():
                    chunk = self._create_text_segment(
                        document, current_chunk.strip(), chunk_id, current_start
                    )
                    chunks.append(chunk)
                    chunk_id += 1
                
                # Start new chunk with overlap
                if chunk_overlap > 0 and chunks:
                    overlap_text = self._get_overlap_text(current_chunk, chunk_overlap)
                    current_chunk = overlap_text + " " + paragraph_text
                else:
                    current_chunk = paragraph_text
                
                current_start = text.find(paragraph_text, current_start)
            else:
                # Add paragraph to current chunk
                if current_chunk:
                    current_chunk += " " + paragraph_text
                else:
                    current_chunk = paragraph_text
                    current_start = text.find(paragraph_text)
        
        # Add final chunk
        if current_chunk.strip():
            chunk = self._create_text_segment(
                document, current_chunk.strip(), chunk_id, current_start
            )
            chunks.append(chunk)
        
        return chunks
    
    def _fixed_size_chunking(
        self,
        document: DocumentInput,
        text: str,
        chunk_size: int,
        chunk_overlap: int
    ) -> List[TextSegment]:
        """
        Perform fixed-size chunking with overlap.
        
        Args:
            document: Source document
            text: Preprocessed text
            chunk_size: Chunk size in characters
            chunk_overlap: Overlap between chunks
            
        Returns:
            List of fixed-size text segments
        """
        chunks = []
        chunk_id = 0
        start = 0
        
        while start < len(text):
            end = min(start + chunk_size, len(text))
            
            # Try to break at word boundary if not at end of text
            if end < len(text):
                # Look for last space within reasonable distance
                last_space = text.rfind(' ', start, end)
                if last_space > start + chunk_size * 0.8:  # At least 80% of target size
                    end = last_space
            
            chunk_text = text[start:end].strip()
            
            if chunk_text:
                chunk = self._create_text_segment(
                    document, chunk_text, chunk_id, start, end
                )
                chunks.append(chunk)
                chunk_id += 1
            
            # Move start position considering overlap
            start = max(start + 1, end - chunk_overlap)
        
        return chunks
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences using regex patterns.
        
        Args:
            text: Text to split
            
        Returns:
            List of sentences
        """
        # Simple sentence splitting (can be improved with NLP libraries)
        sentence_endings = r'[.!?]+\s+'
        sentences = re.split(sentence_endings, text)
        
        # Clean and filter sentences
        return [s.strip() for s in sentences if s.strip()]
    
    def _group_sentences_into_paragraphs(self, sentences: List[str]) -> List[List[str]]:
        """
        Group sentences into logical paragraphs.
        
        Args:
            sentences: List of sentences
            
        Returns:
            List of paragraphs (each paragraph is a list of sentences)
        """
        if not sentences:
            return []
        
        paragraphs = []
        current_paragraph = []
        
        for sentence in sentences:
            current_paragraph.append(sentence)
            
            # Simple heuristic: new paragraph after certain sentence types
            # This is a basic implementation - can be improved with ML models
            if (len(current_paragraph) >= 3 or 
                any(keyword in sentence.lower() for keyword in ['however', 'therefore', 'moreover', 'furthermore'])):
                paragraphs.append(current_paragraph)
                current_paragraph = []
        
        # Add remaining sentences
        if current_paragraph:
            paragraphs.append(current_paragraph)
        
        return paragraphs
    
    def _get_overlap_text(self, text: str, overlap_size: int) -> str:
        """
        Get overlap text from the end of current chunk.
        
        Args:
            text: Source text
            overlap_size: Size of overlap in characters
            
        Returns:
            Overlap text
        """
        if len(text) <= overlap_size:
            return text
        
        # Try to break at word boundary
        overlap_start = len(text) - overlap_size
        space_pos = text.find(' ', overlap_start)
        
        if space_pos != -1 and space_pos < len(text) - overlap_size * 0.5:
            return text[space_pos:].strip()
        else:
            return text[-overlap_size:].strip()
    
    def _create_text_segment(
        self,
        document: DocumentInput,
        content: str,
        chunk_id: int,
        start_char: Optional[int] = None,
        end_char: Optional[int] = None
    ) -> TextSegment:
        """
        Create a TextSegment from chunk data.
        
        Args:
            document: Source document
            content: Chunk content
            chunk_id: Chunk identifier
            start_char: Start position in original text
            end_char: End position in original text
            
        Returns:
            TextSegment instance
        """
        # Generate segment ID
        page_suffix = f"_page_{document.page}" if document.page else ""
        segment_id = f"{document.documentId}{page_suffix}_chunk_{chunk_id}"
        
        segment = TextSegment(
            id=segment_id,
            documentId=document.documentId,
            chunk_id=chunk_id,
            content=content,
            page=document.page,
            start_char=start_char,
            end_char=end_char,
            chunking_strategy=ChunkingStrategy.SEMANTIC if hasattr(self, '_semantic_chunking') else ChunkingStrategy.FIXED_SIZE
        )
        
        # Validate the created segment
        validate_text_segment(segment)
        
        return segment
