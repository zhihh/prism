"""
Retrieval Service for Prism Document Deduplication Service

This module provides vector-based similarity retrieval with fallback mechanisms.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from src.models.processing_models import TextSegment, CandidatePair, RetrievalConfig, RetrievalMethod
from src.utils.math_utils import cosine_similarity, batch_cosine_similarity, calculate_statistics
from src.utils.time_utils import Timer
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class IEmbeddingService(ABC):
    """Interface for text embedding generation."""
    
    @abstractmethod
    async def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            List of embedding vectors
        """
        pass
    
    @abstractmethod
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this service."""
        pass


class IVectorStore(ABC):
    """Interface for vector storage and retrieval."""
    
    @abstractmethod
    async def add_vectors(
        self,
        vectors: List[List[float]],
        metadata: List[Dict[str, Any]]
    ) -> None:
        """
        Add vectors to the store.
        
        Args:
            vectors: List of embedding vectors
            metadata: Metadata for each vector
        """
        pass
    
    @abstractmethod
    async def search_similar(
        self,
        query_vector: List[float],
        k: int = 10,
        threshold: float = 0.7
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """
        Search for similar vectors.
        
        Args:
            query_vector: Query embedding vector
            k: Number of results to return
            threshold: Similarity threshold
            
        Returns:
            List of (id, similarity_score, metadata) tuples
        """
        pass


class IRetrievalService(ABC):
    """Interface for document retrieval services."""
    
    @abstractmethod
    async def retrieve_candidates(
        self,
        segments: List[TextSegment],
        config: RetrievalConfig
    ) -> List[CandidatePair]:
        """
        Retrieve candidate pairs for similarity comparison.
        
        Args:
            segments: Text segments to process
            config: Retrieval configuration
            
        Returns:
            List of candidate pairs
        """
        pass


class RetrievalService(IRetrievalService):
    """
    Concrete implementation of retrieval service with ANN and fallback strategies.
    
    Uses vector similarity search with intelligent fallback to matrix calculations.
    """
    
    def __init__(
        self,
        embedding_service: IEmbeddingService,
        vector_store: Optional[IVectorStore] = None
    ):
        """
        Initialize retrieval service.
        
        Args:
            embedding_service: Service for generating embeddings
            vector_store: Vector storage service (optional, enables ANN search)
        """
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.embedding_cache: Dict[str, List[float]] = {}
    
    async def retrieve_candidates(
        self,
        segments: List[TextSegment],
        config: RetrievalConfig
    ) -> List[CandidatePair]:
        """
        Retrieve candidate pairs using adaptive strategy.
        
        Args:
            segments: Text segments to process
            config: Retrieval configuration
            
        Returns:
            List of candidate pairs with similarity scores
        """
        if not segments:
            return []
        
        if len(segments) < 2:
            logger.warning("Less than 2 segments provided, no pairs can be formed")
            return []
        
        with Timer() as timer:
            # Generate embeddings for all segments
            embeddings = await self._get_embeddings_for_segments(segments)
            
            # Try ANN search first if vector store is available
            if self.vector_store and len(segments) >= config.min_segments_for_ann:
                try:
                    candidates = await self._ann_retrieval(segments, embeddings, config)
                    
                    if len(candidates) >= config.min_candidates:
                        logger.info(
                            f"ANN retrieval successful: {len(candidates)} candidates found",
                            extra={
                                'segment_count': len(segments),
                                'candidate_count': len(candidates),
                                'retrieval_time': timer.elapsed_seconds
                            }
                        )
                        return candidates
                    else:
                        logger.warning(
                            f"ANN retrieval found insufficient candidates ({len(candidates)} < {config.min_candidates}), "
                            f"falling back to matrix calculation"
                        )
                
                except Exception as e:
                    logger.warning(f"ANN retrieval failed: {e}, falling back to matrix calculation")
            
            # Fallback to matrix-based similarity calculation
            candidates = await self._matrix_retrieval(segments, embeddings, config)
            
            logger.info(
                f"Matrix retrieval completed: {len(candidates)} candidates found",
                extra={
                    'segment_count': len(segments),
                    'candidate_count': len(candidates),
                    'retrieval_time': timer.elapsed_seconds
                }
            )
            
            return candidates
    
    async def _get_embeddings_for_segments(self, segments: List[TextSegment]) -> List[List[float]]:
        """
        Get embeddings for segments, using cache when possible.
        
        Args:
            segments: Text segments
            
        Returns:
            List of embedding vectors
        """
        embeddings = []
        texts_to_embed = []
        indices_to_embed = []
        
        # Check cache first
        for i, segment in enumerate(segments):
            cache_key = f"{segment.id}_{hash(segment.content)}"
            
            if cache_key in self.embedding_cache:
                embeddings.append(self.embedding_cache[cache_key])
            else:
                embeddings.append(None)  # Placeholder
                texts_to_embed.append(segment.content)
                indices_to_embed.append(i)
        
        # Generate embeddings for uncached segments
        if texts_to_embed:
            with Timer() as timer:
                new_embeddings = await self.embedding_service.generate_embeddings(texts_to_embed)
                
                # Update cache and result list
                for idx, embedding in zip(indices_to_embed, new_embeddings):
                    segment = segments[idx]
                    cache_key = f"{segment.id}_{hash(segment.content)}"
                    self.embedding_cache[cache_key] = embedding
                    embeddings[idx] = embedding
                
                logger.debug(
                    f"Generated {len(new_embeddings)} new embeddings",
                    extra={
                        'embedding_time': timer.elapsed_seconds,
                        'cached_count': len(segments) - len(texts_to_embed),
                        'new_count': len(new_embeddings)
                    }
                )
        
        return embeddings
    
    async def _ann_retrieval(
        self,
        segments: List[TextSegment],
        embeddings: List[List[float]],
        config: RetrievalConfig
    ) -> List[CandidatePair]:
        """
        Perform ANN-based retrieval using vector store.
        
        Args:
            segments: Text segments
            embeddings: Corresponding embeddings
            config: Retrieval configuration
            
        Returns:
            List of candidate pairs
        """
        candidates = []
        
        # Add all embeddings to vector store with metadata
        metadata = [
            {
                'segment_id': segment.id,
                'document_id': segment.documentId,
                'chunk_id': segment.chunk_id,
                'content_hash': hash(segment.content)
            }
            for segment in segments
        ]
        
        if self.vector_store is not None:
            await self.vector_store.add_vectors(embeddings, metadata)
        else:
            raise RuntimeError("Vector store is required for ANN retrieval")
        
        # Search for similar segments for each segment
        for i, (segment, embedding) in enumerate(zip(segments, embeddings)):
            # Search for similar vectors
            if self.vector_store is not None:
                similar_results = await self.vector_store.search_similar(
                    query_vector=embedding,
                    k=config.top_k + 1,  # +1 to exclude self
                    threshold=config.similarity_threshold
                )
            else:
                continue
            
            # Process results and create candidate pairs
            for result_id, similarity, result_metadata in similar_results:
                # Skip self-matches
                if result_metadata['segment_id'] == segment.id:
                    continue
                
                # Find the corresponding segment
                target_segment = next(
                    (s for s in segments if s.id == result_metadata['segment_id']),
                    None
                )
                
                if target_segment is None:
                    continue
                
                # Skip pairs from the same document if configured
                if (not config.include_same_document and 
                    segment.documentId == target_segment.documentId):
                    continue
                
                # Create candidate pair
                candidate = CandidatePair(
                    segment1=segment,
                    segment2=target_segment,
                    similarity_score=similarity,
                    retrieval_method=RetrievalMethod.ANN
                )
                
                candidates.append(candidate)
        
        # Remove duplicate pairs and apply limits
        candidates = self._deduplicate_and_limit_pairs(candidates, config)
        
        return candidates
    
    async def _matrix_retrieval(
        self,
        segments: List[TextSegment],
        embeddings: List[List[float]],
        config: RetrievalConfig
    ) -> List[CandidatePair]:
        """
        Perform matrix-based similarity calculation.
        
        Args:
            segments: Text segments
            embeddings: Corresponding embeddings
            config: Retrieval configuration
            
        Returns:
            List of candidate pairs
        """
        candidates = []
        
        # Convert embeddings to numpy array for efficient computation
        embedding_matrix = np.array(embeddings)
        
        # Calculate similarity matrix
        with Timer() as timer:
            # Use numpy-based calculation for efficiency
            similarity_matrix = np.dot(embedding_matrix, embedding_matrix.T)
            
            logger.debug(
                f"Calculated similarity matrix ({len(segments)}x{len(segments)})",
                extra={'calculation_time': timer.elapsed_seconds}
            )
        
        # Extract candidate pairs above threshold
        for i in range(len(segments)):
            for j in range(i + 1, len(segments)):
                similarity = similarity_matrix[i][j]
                
                # Check similarity threshold
                if similarity < config.similarity_threshold:
                    continue
                
                segment1, segment2 = segments[i], segments[j]
                
                # Skip pairs from the same document if configured
                if (not config.include_same_document and 
                    segment1.documentId == segment2.documentId):
                    continue
                
                # Create candidate pair
                candidate = CandidatePair(
                    segment1=segment1,
                    segment2=segment2,
                    similarity_score=float(similarity),
                    retrieval_method=RetrievalMethod.MATRIX
                )
                
                candidates.append(candidate)
        
        # Sort by similarity score and apply limits
        candidates.sort(key=lambda x: x.similarity_score, reverse=True)
        
        if config.max_candidates:
            candidates = candidates[:config.max_candidates]
        
        return candidates
    
    def _deduplicate_and_limit_pairs(
        self,
        candidates: List[CandidatePair],
        config: RetrievalConfig
    ) -> List[CandidatePair]:
        """
        Remove duplicate pairs and apply configuration limits.
        
        Args:
            candidates: Raw candidate pairs
            config: Retrieval configuration
            
        Returns:
            Deduplicated and limited candidate pairs
        """
        # Create set of unique pairs (order-independent)
        seen_pairs = set()
        unique_candidates = []
        
        for candidate in candidates:
            # Create a canonical pair key (smaller ID first)
            pair_key = tuple(sorted([candidate.segment1.id, candidate.segment2.id]))
            
            if pair_key not in seen_pairs:
                seen_pairs.add(pair_key)
                unique_candidates.append(candidate)
        
        # Sort by similarity score
        unique_candidates.sort(key=lambda x: x.similarity_score, reverse=True)
        
        # Apply limits
        if config.max_candidates:
            unique_candidates = unique_candidates[:config.max_candidates]
        
        # Calculate statistics
        if unique_candidates:
            scores = [c.similarity_score for c in unique_candidates]
            stats = calculate_statistics(scores)
            
            logger.debug(
                f"Candidate pair statistics",
                extra={
                    'total_pairs': len(unique_candidates),
                    'avg_similarity': stats['mean'],
                    'min_similarity': stats['min'],
                    'max_similarity': stats['max'],
                    'std_similarity': stats['std']
                }
            )
        
        return unique_candidates


class MockEmbeddingService(IEmbeddingService):
    """Mock embedding service for testing and development."""
    
    def __init__(self, dimension: int = 384):
        """
        Initialize mock embedding service.
        
        Args:
            dimension: Embedding vector dimension
        """
        self.dimension = dimension
    
    async def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate mock embeddings based on text hashes.
        
        Args:
            texts: List of text strings
            
        Returns:
            List of mock embedding vectors
        """
        embeddings = []
        
        for text in texts:
            # Create deterministic but varied embeddings based on text content
            text_hash = hash(text)
            np.random.seed(abs(text_hash) % (2**32))
            
            # Generate random vector and normalize
            vector = np.random.normal(0, 1, self.dimension)
            vector = vector / np.linalg.norm(vector)
            
            embeddings.append(vector.tolist())
        
        logger.debug(f"Generated {len(embeddings)} mock embeddings")
        return embeddings
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of mock embeddings."""
        return self.dimension


class InMemoryVectorStore(IVectorStore):
    """In-memory vector store for testing and development."""
    
    def __init__(self):
        """Initialize in-memory vector store."""
        self.vectors: List[List[float]] = []
        self.metadata: List[Dict[str, Any]] = []
    
    async def add_vectors(
        self,
        vectors: List[List[float]],
        metadata: List[Dict[str, Any]]
    ) -> None:
        """
        Add vectors to memory store.
        
        Args:
            vectors: List of embedding vectors
            metadata: Metadata for each vector
        """
        if len(vectors) != len(metadata):
            raise ValueError("Vectors and metadata lists must have the same length")
        
        self.vectors.extend(vectors)
        self.metadata.extend(metadata)
        
        logger.debug(f"Added {len(vectors)} vectors to in-memory store")
    
    async def search_similar(
        self,
        query_vector: List[float],
        k: int = 10,
        threshold: float = 0.7
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """
        Search for similar vectors in memory.
        
        Args:
            query_vector: Query embedding vector
            k: Number of results to return
            threshold: Similarity threshold
            
        Returns:
            List of (id, similarity_score, metadata) tuples
        """
        if not self.vectors:
            return []
        
        # Calculate similarities
        similarities = []
        query_array = np.array(query_vector)
        
        for i, stored_vector in enumerate(self.vectors):
            stored_array = np.array(stored_vector)
            # Use numpy dot product for cosine similarity
            similarity = np.dot(query_array, stored_array) / (np.linalg.norm(query_array) * np.linalg.norm(stored_array))
            
            if similarity >= threshold:
                similarities.append((i, float(similarity)))
        
        # Sort by similarity and take top k
        similarities.sort(key=lambda x: x[1], reverse=True)
        similarities = similarities[:k]
        
        # Format results
        results = []
        for idx, similarity in similarities:
            metadata = self.metadata[idx]
            segment_id = metadata.get('segment_id', f'segment_{idx}')
            results.append((segment_id, float(similarity), metadata))
        
        return results
