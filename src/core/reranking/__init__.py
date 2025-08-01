"""
Reranking Service for Prism Document Deduplication Service

This module provides candidate reranking using advanced similarity techniques.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from src.models.processing_models import CandidatePair, TextSegment, ValidationResult
from src.utils.text_utils import clean_text, extract_sentences
from src.utils.math_utils import cosine_similarity, calculate_statistics
from src.utils.time_utils import Timer
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class IRerankingService(ABC):
    """Interface for candidate reranking services."""
    
    @abstractmethod
    async def rerank_candidates(
        self,
        candidates: List[CandidatePair],
        **kwargs
    ) -> List[CandidatePair]:
        """
        Rerank candidate pairs using advanced similarity techniques.
        
        Args:
            candidates: List of candidate pairs to rerank
            **kwargs: Additional reranking parameters
            
        Returns:
            Reranked list of candidate pairs
        """
        pass


class RerankingService(IRerankingService):
    """
    Concrete implementation of reranking service with multiple strategies.
    
    Combines semantic, lexical, and structural similarity features.
    """
    
    def __init__(
        self,
        enable_semantic_features: bool = True,
        enable_lexical_features: bool = True,
        enable_structural_features: bool = True,
        semantic_weight: float = 0.5,
        lexical_weight: float = 0.3,
        structural_weight: float = 0.2
    ):
        """
        Initialize reranking service.
        
        Args:
            enable_semantic_features: Use semantic similarity features
            enable_lexical_features: Use lexical similarity features
            enable_structural_features: Use structural similarity features
            semantic_weight: Weight for semantic features
            lexical_weight: Weight for lexical features
            structural_weight: Weight for structural features
        """
        self.enable_semantic_features = enable_semantic_features
        self.enable_lexical_features = enable_lexical_features
        self.enable_structural_features = enable_structural_features
        
        # Normalize weights
        total_weight = semantic_weight + lexical_weight + structural_weight
        self.semantic_weight = semantic_weight / total_weight
        self.lexical_weight = lexical_weight / total_weight
        self.structural_weight = structural_weight / total_weight
        
        logger.info(
            f"Initialized reranking service with weights: "
            f"semantic={self.semantic_weight:.2f}, "
            f"lexical={self.lexical_weight:.2f}, "
            f"structural={self.structural_weight:.2f}"
        )
    
    async def rerank_candidates(
        self,
        candidates: List[CandidatePair],
        **kwargs
    ) -> List[CandidatePair]:
        """
        Rerank candidates using combined similarity features.
        
        Args:
            candidates: List of candidate pairs
            **kwargs: Additional parameters
            
        Returns:
            Reranked candidate pairs with updated scores
        """
        if not candidates:
            return []
        
        with Timer() as timer:
            reranked_candidates = []
            
            for candidate in candidates:
                # Calculate feature scores
                feature_scores = await self._calculate_features(candidate)
                
                # Combine scores using weighted average
                rerank_score = self._combine_scores(feature_scores)
                
                # Update candidate with rerank score
                updated_candidate = CandidatePair(
                    segment1=candidate.segment1,
                    segment2=candidate.segment2,
                    similarity_score=candidate.similarity_score,
                    retrieval_method=candidate.retrieval_method,
                    rerank_score=rerank_score,
                    rerank_timestamp=kwargs.get('timestamp')
                )
                
                reranked_candidates.append(updated_candidate)
            
            # Sort by rerank score
            reranked_candidates.sort(key=lambda x: x.rerank_score or 0.0, reverse=True)
            
            logger.info(
                f"Reranked {len(candidates)} candidates",
                extra={
                    'candidate_count': len(candidates),
                    'reranking_time': timer.elapsed_seconds,
                    'avg_rerank_score': sum(c.rerank_score or 0 for c in reranked_candidates) / len(reranked_candidates)
                }
            )
            
            return reranked_candidates
    
    async def _calculate_features(self, candidate: CandidatePair) -> Dict[str, float]:
        """
        Calculate various similarity features for a candidate pair.
        
        Args:
            candidate: Candidate pair to analyze
            
        Returns:
            Dictionary of feature scores
        """
        features = {}
        
        text1 = candidate.segment1.content
        text2 = candidate.segment2.content
        
        # Semantic features (use original similarity as base)
        if self.enable_semantic_features:
            features['semantic_similarity'] = candidate.similarity_score
        
        # Lexical features
        if self.enable_lexical_features:
            features.update(self._calculate_lexical_features(text1, text2))
        
        # Structural features
        if self.enable_structural_features:
            features.update(self._calculate_structural_features(
                candidate.segment1, candidate.segment2
            ))
        
        return features
    
    def _calculate_lexical_features(self, text1: str, text2: str) -> Dict[str, float]:
        """
        Calculate lexical similarity features.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Dictionary of lexical features
        """
        features = {}
        
        # Clean texts
        clean1 = clean_text(text1, remove_extra_whitespace=True)
        clean2 = clean_text(text2, remove_extra_whitespace=True)
        
        # Jaccard similarity (word-level)
        words1 = set(clean1.lower().split())
        words2 = set(clean2.lower().split())
        
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        features['jaccard_similarity'] = intersection / union if union > 0 else 0.0
        
        # Character-level similarity
        chars1 = set(clean1.lower())
        chars2 = set(clean2.lower())
        
        char_intersection = len(chars1.intersection(chars2))
        char_union = len(chars1.union(chars2))
        
        features['char_jaccard'] = char_intersection / char_union if char_union > 0 else 0.0
        
        # Length ratio feature
        len1, len2 = len(clean1), len(clean2)
        features['length_ratio'] = min(len1, len2) / max(len1, len2) if max(len1, len2) > 0 else 0.0
        
        # Common subsequence features
        features['longest_common_subsequence'] = self._lcs_ratio(clean1, clean2)
        
        return features
    
    def _calculate_structural_features(
        self,
        segment1: TextSegment,
        segment2: TextSegment
    ) -> Dict[str, float]:
        """
        Calculate structural similarity features.
        
        Args:
            segment1: First text segment
            segment2: Second text segment
            
        Returns:
            Dictionary of structural features
        """
        features = {}
        
        # Document structure features
        features['same_document'] = 1.0 if segment1.documentId == segment2.documentId else 0.0
        features['same_page'] = 1.0 if segment1.page == segment2.page else 0.0
        
        # Position features (if available)
        if segment1.start_char is not None and segment2.start_char is not None:
            # Distance between segments in characters
            char_distance = abs(segment1.start_char - segment2.start_char)
            # Normalize by document length approximation
            features['position_distance'] = min(1.0, char_distance / 10000)  # Assume 10k chars max
        
        # Sentence structure features
        sentences1 = extract_sentences(segment1.content)
        sentences2 = extract_sentences(segment2.content)
        
        features['sentence_count_ratio'] = (
            min(len(sentences1), len(sentences2)) / max(len(sentences1), len(sentences2))
            if max(len(sentences1), len(sentences2)) > 0 else 0.0
        )
        
        # Paragraph structure (simple heuristic)
        paragraphs1 = segment1.content.count('\n\n') + 1
        paragraphs2 = segment2.content.count('\n\n') + 1
        
        features['paragraph_count_ratio'] = (
            min(paragraphs1, paragraphs2) / max(paragraphs1, paragraphs2)
        )
        
        return features
    
    def _combine_scores(self, features: Dict[str, float]) -> float:
        """
        Combine feature scores into final rerank score.
        
        Args:
            features: Dictionary of feature scores
            
        Returns:
            Combined rerank score
        """
        score = 0.0
        
        # Semantic component
        if self.enable_semantic_features and 'semantic_similarity' in features:
            score += self.semantic_weight * features['semantic_similarity']
        
        # Lexical component
        if self.enable_lexical_features:
            lexical_score = 0.0
            lexical_features = ['jaccard_similarity', 'char_jaccard', 'length_ratio', 'longest_common_subsequence']
            
            valid_lexical = [features.get(f, 0.0) for f in lexical_features if f in features]
            if valid_lexical:
                lexical_score = sum(valid_lexical) / len(valid_lexical)
            
            score += self.lexical_weight * lexical_score
        
        # Structural component
        if self.enable_structural_features:
            structural_score = 0.0
            structural_features = ['same_document', 'same_page', 'position_distance', 
                                  'sentence_count_ratio', 'paragraph_count_ratio']
            
            valid_structural = [features.get(f, 0.0) for f in structural_features if f in features]
            if valid_structural:
                # Note: position_distance is inverted (lower is better)
                if 'position_distance' in features:
                    structural_values = [features.get(f, 0.0) for f in structural_features if f in features and f != 'position_distance']
                    if 'position_distance' in features:
                        structural_values.append(1.0 - features['position_distance'])
                else:
                    structural_values = valid_structural
                
                structural_score = sum(structural_values) / len(structural_values) if structural_values else 0.0
            
            score += self.structural_weight * structural_score
        
        return max(0.0, min(1.0, score))  # Clamp to [0, 1]
    
    def _lcs_ratio(self, text1: str, text2: str) -> float:
        """
        Calculate longest common subsequence ratio.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            LCS ratio (0.0 to 1.0)
        """
        def lcs_length(s1: str, s2: str) -> int:
            """Calculate LCS length using dynamic programming."""
            m, n = len(s1), len(s2)
            
            # Create DP table
            dp = [[0] * (n + 1) for _ in range(m + 1)]
            
            # Fill DP table
            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    if s1[i-1] == s2[j-1]:
                        dp[i][j] = dp[i-1][j-1] + 1
                    else:
                        dp[i][j] = max(dp[i-1][j], dp[i][j-1])
            
            return dp[m][n]
        
        if not text1 or not text2:
            return 0.0
        
        lcs_len = lcs_length(text1, text2)
        max_len = max(len(text1), len(text2))
        
        return lcs_len / max_len if max_len > 0 else 0.0


class SimpleRerankingService(IRerankingService):
    """
    Simple reranking service that just sorts by original similarity score.
    
    Useful for testing and baseline comparisons.
    """
    
    async def rerank_candidates(
        self,
        candidates: List[CandidatePair],
        **kwargs
    ) -> List[CandidatePair]:
        """
        Simple reranking based on original similarity scores.
        
        Args:
            candidates: List of candidate pairs
            **kwargs: Ignored
            
        Returns:
            Candidates sorted by similarity score
        """
        if not candidates:
            return []
        
        # Sort by similarity score
        sorted_candidates = sorted(
            candidates,
            key=lambda x: x.similarity_score,
            reverse=True
        )
        
        # Add rerank scores equal to similarity scores
        reranked = []
        for candidate in sorted_candidates:
            updated_candidate = CandidatePair(
                segment1=candidate.segment1,
                segment2=candidate.segment2,
                similarity_score=candidate.similarity_score,
                retrieval_method=candidate.retrieval_method,
                rerank_score=candidate.similarity_score,
                rerank_timestamp=kwargs.get('timestamp')
            )
            reranked.append(updated_candidate)
        
        logger.info(f"Simple reranking completed for {len(candidates)} candidates")
        
        return reranked
