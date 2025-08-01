"""
LLM Service for Prism Document Deduplication Service

This module provides language model integration for advanced duplicate detection.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass
import hashlib
from src.models.processing_models import CandidatePair, TextSegment, DuplicateResult
from src.utils.text_utils import clean_text
from src.utils.time_utils import Timer, get_current_timestamp
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class LLMPromptTemplate:
    """Template for LLM prompts."""
    
    system_prompt: str
    user_prompt_template: str
    response_format: str = "json"
    max_tokens: int = 500
    temperature: float = 0.1


class ILLMService(ABC):
    """Interface for language model services."""
    
    @abstractmethod
    async def analyze_similarity(
        self,
        text1: str,
        text2: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Analyze similarity between two texts using LLM.
        
        Args:
            text1: First text
            text2: Second text
            context: Additional context information
            
        Returns:
            Analysis result with similarity score and reasoning
        """
        pass
    
    @abstractmethod
    async def generate_explanation(
        self,
        candidate: CandidatePair,
        duplicate_result: DuplicateResult
    ) -> str:
        """
        Generate human-readable explanation for duplicate detection result.
        
        Args:
            candidate: Candidate pair
            duplicate_result: Detection result
            
        Returns:
            Explanation text
        """
        pass


class LLMService(ILLMService):
    """
    Concrete implementation of LLM service for duplicate detection.
    
    Integrates with language models to provide semantic analysis and explanations.
    """
    
    def __init__(
        self,
        model_name: str = "gpt-3.5-turbo",
        api_key: Optional[str] = None,
        enable_caching: bool = True,
        max_concurrent_requests: int = 5
    ):
        """
        Initialize LLM service.
        
        Args:
            model_name: Name of the language model to use
            api_key: API key for the LLM service
            enable_caching: Whether to cache LLM responses
            max_concurrent_requests: Maximum concurrent requests
        """
        self.model_name = model_name
        self.api_key = api_key
        self.enable_caching = enable_caching
        self.max_concurrent_requests = max_concurrent_requests
        
        # Response cache
        self.response_cache: Dict[str, Dict[str, Any]] = {}
        
        # Initialize prompt templates
        self._initialize_templates()
        
        logger.info(f"Initialized LLM service with model: {model_name}")
    
    def _initialize_templates(self) -> None:
        """Initialize prompt templates for different tasks."""
        
        self.similarity_template = LLMPromptTemplate(
            system_prompt="""You are an expert at analyzing document similarity and detecting duplicates. 
Your task is to determine if two text segments are duplicates or near-duplicates.

Consider the following criteria:
1. Semantic similarity - Do they convey the same meaning?
2. Content overlap - How much content is shared?
3. Structural similarity - Are they formatted similarly?
4. Intent similarity - Do they serve the same purpose?

Respond with a JSON object containing:
- similarity_score: float between 0.0 and 1.0
- is_duplicate: boolean
- confidence: float between 0.0 and 1.0
- reasoning: string explaining your analysis
- key_similarities: list of key similar elements
- key_differences: list of key differences""",
            
            user_prompt_template="""Please analyze these two text segments for similarity:

Text 1:
{text1}

Text 2:
{text2}

Additional Context:
- Document 1 ID: {doc1_id}
- Document 2 ID: {doc2_id}
- Page 1: {page1}
- Page 2: {page2}

Analyze and respond in JSON format.""",
            
            max_tokens=800,
            temperature=0.1
        )
        
        self.explanation_template = LLMPromptTemplate(
            system_prompt="""You are an expert at explaining duplicate detection results in clear, 
human-readable language. Your explanations should be concise but informative, helping users 
understand why two documents or text segments were identified as duplicates or similar.

Focus on:
1. The main reasons for the similarity
2. Key overlapping content
3. Confidence level in the detection
4. Any notable differences""",
            
            user_prompt_template="""Please provide a clear explanation for this duplicate detection result:

Original Similarity Score: {similarity_score}
Rerank Score: {rerank_score}
Final Determination: {is_duplicate}

Text Segment 1 (from {doc1_id}):
{text1}

Text Segment 2 (from {doc2_id}):
{text2}

Detection Method: {method}
Confidence: {confidence}

Provide a clear, concise explanation of why these were identified as duplicates or similar content.""",
            
            max_tokens=300,
            temperature=0.2
        )
    
    async def analyze_similarity(
        self,
        text1: str,
        text2: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Analyze similarity using LLM.
        
        Args:
            text1: First text
            text2: Second text
            context: Additional context (document IDs, pages, etc.)
            
        Returns:
            LLM analysis result
        """
        if not text1.strip() or not text2.strip():
            return {
                'similarity_score': 0.0,
                'is_duplicate': False,
                'confidence': 1.0,
                'reasoning': 'One or both texts are empty',
                'key_similarities': [],
                'key_differences': ['Empty content']
            }
        
        # Check cache first
        cache_key = self._get_cache_key(text1, text2, context)
        if self.enable_caching and cache_key in self.response_cache:
            logger.debug(f"Using cached LLM response for similarity analysis")
            return self.response_cache[cache_key]
        
        with Timer() as timer:
            try:
                # Prepare context
                ctx = context or {}
                
                # Format prompt
                prompt = self.similarity_template.user_prompt_template.format(
                    text1=clean_text(text1)[:2000],  # Limit text length
                    text2=clean_text(text2)[:2000],
                    doc1_id=ctx.get('doc1_id', 'unknown'),
                    doc2_id=ctx.get('doc2_id', 'unknown'),
                    page1=ctx.get('page1', 'unknown'),
                    page2=ctx.get('page2', 'unknown')
                )
                
                # Call LLM (mock implementation for now)
                response = await self._call_llm(
                    system_prompt=self.similarity_template.system_prompt,
                    user_prompt=prompt,
                    template=self.similarity_template
                )
                
                # Cache response
                if self.enable_caching and isinstance(response, dict):
                    self.response_cache[cache_key] = response
                
                logger.info(
                    f"LLM similarity analysis completed",
                    extra={
                        'analysis_time': timer.elapsed_seconds,
                        'similarity_score': response.get('similarity_score', 0.0) if isinstance(response, dict) else 0.0,
                        'is_duplicate': response.get('is_duplicate', False) if isinstance(response, dict) else False
                    }
                )
                
                return response if isinstance(response, dict) else {
                    'similarity_score': 0.5,
                    'is_duplicate': False,
                    'confidence': 0.0,
                    'reasoning': str(response),
                    'key_similarities': [],
                    'key_differences': []
                }
                
            except Exception as e:
                logger.error(f"LLM similarity analysis failed: {e}")
                # Return fallback response
                return {
                    'similarity_score': 0.5,  # Neutral score
                    'is_duplicate': False,
                    'confidence': 0.0,
                    'reasoning': f'LLM analysis failed: {str(e)}',
                    'key_similarities': [],
                    'key_differences': []
                }
    
    async def generate_explanation(
        self,
        candidate: CandidatePair,
        duplicate_result: DuplicateResult
    ) -> str:
        """
        Generate explanation for duplicate detection result.
        
        Args:
            candidate: Candidate pair
            duplicate_result: Detection result
            
        Returns:
            Human-readable explanation
        """
        with Timer() as timer:
            try:
                # Format prompt
                prompt = self.explanation_template.user_prompt_template.format(
                    similarity_score=candidate.similarity_score,
                    rerank_score=candidate.rerank_score or 'N/A',
                    is_duplicate=duplicate_result.is_duplicate,
                    text1=candidate.segment1.content[:1000],
                    text2=candidate.segment2.content[:1000],
                    doc1_id=candidate.segment1.documentId,
                    doc2_id=candidate.segment2.documentId,
                    method=candidate.retrieval_method.value,
                    confidence=duplicate_result.confidence_score
                )
                
                # Call LLM
                response = await self._call_llm(
                    system_prompt=self.explanation_template.system_prompt,
                    user_prompt=prompt,
                    template=self.explanation_template
                )
                
                explanation = response if isinstance(response, str) else response.get('explanation', 'No explanation generated')
                
                logger.debug(
                    f"Generated explanation for duplicate result",
                    extra={'generation_time': timer.elapsed_seconds}
                )
                
                return explanation
                
            except Exception as e:
                logger.error(f"Explanation generation failed: {e}")
                # Return fallback explanation
                return (
                    f"Documents were identified as {'duplicates' if duplicate_result.is_duplicate else 'similar'} "
                    f"with a similarity score of {candidate.similarity_score:.2f} "
                    f"(confidence: {duplicate_result.confidence_score:.2f}). "
                    f"Detection method: {candidate.retrieval_method.value}."
                )
    
    async def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        template: LLMPromptTemplate
    ) -> Union[str, Dict[str, Any]]:
        """
        Call the language model API.
        
        Args:
            system_prompt: System prompt
            user_prompt: User prompt
            template: Prompt template with settings
            
        Returns:
            LLM response
        """
        # Mock implementation - replace with actual LLM API calls
        logger.debug(f"Calling LLM model: {self.model_name}")
        
        # Simulate different response types based on template
        if "similarity" in system_prompt.lower():
            # Simulate similarity analysis response
            text_similarity = min(0.9, len(set(user_prompt.split())) / 100)  # Simple heuristic
            
            return {
                'similarity_score': round(text_similarity, 2),
                'is_duplicate': text_similarity > 0.7,
                'confidence': 0.8,
                'reasoning': 'Based on semantic content analysis and structural comparison',
                'key_similarities': ['Similar vocabulary', 'Related concepts'],
                'key_differences': ['Different phrasing', 'Varied structure']
            }
        else:
            # Simulate explanation response
            return (
                "The documents show significant content overlap with similar semantic meaning. "
                "Key similarities include shared terminology and concepts, while differences "
                "are mainly in phrasing and structure."
            )
    
    def _get_cache_key(
        self,
        text1: str,
        text2: str,
        context: Optional[Dict[str, Any]]
    ) -> str:
        """
        Generate cache key for LLM response.
        
        Args:
            text1: First text
            text2: Second text
            context: Context information
            
        Returns:
            Cache key string
        """
        import hashlib
        
        # Create deterministic key from inputs
        content = f"{text1}|{text2}|{str(context or {})}"
        return hashlib.md5(content.encode('utf-8')).hexdigest()


class MockLLMService(ILLMService):
    """Mock LLM service for testing and development."""
    
    def __init__(self):
        """Initialize mock LLM service."""
        logger.info("Initialized mock LLM service")
    
    async def analyze_similarity(
        self,
        text1: str,
        text2: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Mock similarity analysis based on simple heuristics.
        
        Args:
            text1: First text
            text2: Second text
            context: Ignored
            
        Returns:
            Mock analysis result
        """
        if not text1.strip() or not text2.strip():
            return {
                'similarity_score': 0.0,
                'is_duplicate': False,
                'confidence': 1.0,
                'reasoning': 'Empty content detected',
                'key_similarities': [],
                'key_differences': ['Empty content']
            }
        
        # Simple similarity based on word overlap
        words1 = set(clean_text(text1).lower().split())
        words2 = set(clean_text(text2).lower().split())
        
        if not words1 or not words2:
            similarity = 0.0
            intersection = 0
            union = len(words1) + len(words2)
        else:
            intersection = len(words1.intersection(words2))
            union = len(words1.union(words2))
            similarity = intersection / union if union > 0 else 0.0
        
        is_duplicate = similarity > 0.7
        confidence = min(0.9, similarity + 0.1)
        
        return {
            'similarity_score': round(similarity, 2),
            'is_duplicate': is_duplicate,
            'confidence': round(confidence, 2),
            'reasoning': f'Word overlap analysis: {intersection}/{union} words shared',
            'key_similarities': list(words1.intersection(words2))[:5],
            'key_differences': list(words1.symmetric_difference(words2))[:5]
        }
    
    async def generate_explanation(
        self,
        candidate: CandidatePair,
        duplicate_result: DuplicateResult
    ) -> str:
        """
        Generate mock explanation.
        
        Args:
            candidate: Candidate pair
            duplicate_result: Detection result
            
        Returns:
            Mock explanation
        """
        status = "duplicates" if duplicate_result.is_duplicate else "similar content"
        method = candidate.retrieval_method.value
        score = candidate.similarity_score
        confidence = duplicate_result.confidence_score
        
        return (
            f"These text segments were identified as {status} using {method} retrieval "
            f"with a similarity score of {score:.2f} and confidence of {confidence:.2f}. "
            f"The analysis is based on content overlap and semantic similarity patterns."
        )
