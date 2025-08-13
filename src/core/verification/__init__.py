"""
Verification Service for Prism Document Deduplication Service

This module provides final verification and quality control for duplicate detection.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from src.models.processing_models import CandidatePair, DuplicateResult, ValidationResult
from src.utils.math_utils import calculate_statistics
from src.utils.time_utils import Timer, get_current_timestamp
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class VerificationConfig:
    """Configuration for verification process."""
    
    # Threshold settings
    similarity_threshold: float = 0.7
    rerank_threshold: float = 0.75
    llm_threshold: float = 0.8
    
    # Quality control
    min_confidence: float = 0.6
    require_multiple_signals: bool = True
    max_false_positive_rate: float = 0.05
    
    # Performance settings
    enable_batch_processing: bool = True
    batch_size: int = 32
    timeout_seconds: float = 60.0


class IVerificationService(ABC):
    """Interface for verification services."""
    
    @abstractmethod
    async def verify_candidates(
        self,
        candidates: List[CandidatePair],
        config: VerificationConfig,
        **kwargs
    ) -> List[DuplicateResult]:
        """
        Verify candidate pairs and produce final duplicate results.
        
        Args:
            candidates: List of candidate pairs to verify
            config: Verification configuration
            **kwargs: Additional verification parameters
            
        Returns:
            List of verified duplicate results
        """
        pass
    
    @abstractmethod
    def validate_results(
        self,
        results: List[DuplicateResult],
        config: VerificationConfig
    ) -> ValidationResult:
        """
        Validate the quality of verification results.
        
        Args:
            results: List of duplicate results
            config: Verification configuration
            
        Returns:
            Validation result with quality metrics
        """
        pass


class VerificationService(IVerificationService):
    """
    Concrete implementation of verification service.
    
    Combines multiple signals to make final duplicate determination with confidence scoring.
    """
    
    def __init__(
        self,
        enable_statistical_validation: bool = True,
        enable_consistency_checks: bool = True,
        enable_confidence_calibration: bool = True
    ):
        """
        Initialize verification service.
        
        Args:
            enable_statistical_validation: Use statistical validation
            enable_consistency_checks: Perform consistency checks
            enable_confidence_calibration: Calibrate confidence scores
        """
        self.enable_statistical_validation = enable_statistical_validation
        self.enable_consistency_checks = enable_consistency_checks
        self.enable_confidence_calibration = enable_confidence_calibration
        
        logger.info(
            f"Initialized verification service with statistical_validation={enable_statistical_validation}, "
            f"consistency_checks={enable_consistency_checks}, confidence_calibration={enable_confidence_calibration}"
        )
    
    async def verify_candidates(
        self,
        candidates: List[CandidatePair],
        config: VerificationConfig,
        **kwargs
    ) -> List[DuplicateResult]:
        """
        Verify candidates using multi-signal approach.
        
        Args:
            candidates: Candidate pairs to verify
            config: Verification configuration
            **kwargs: Additional parameters (llm_results, etc.)
            
        Returns:
            List of verified duplicate results
        """
        if not candidates:
            return []
        
        with Timer() as timer:
            results = []
            llm_results = kwargs.get('llm_results', {})
            
            # Process candidates in batches if enabled
            if config.enable_batch_processing:
                batch_size = config.batch_size
                batches = [candidates[i:i+batch_size] for i in range(0, len(candidates), batch_size)]
            else:
                batches = [candidates]
            
            for batch in batches:
                batch_results = await self._verify_batch(batch, config, llm_results)
                results.extend(batch_results)
            
            # Apply post-processing
            if self.enable_statistical_validation:
                results = self._apply_statistical_validation(results, config)
            
            if self.enable_consistency_checks:
                results = self._apply_consistency_checks(results, config)
            
            if self.enable_confidence_calibration:
                results = self._calibrate_confidence_scores(results, config)
            
            logger.info(
                f"Verified {len(candidates)} candidates, found {sum(1 for r in results if r.is_duplicate)} duplicates",
                extra={
                    'verification_time': timer.elapsed_seconds,
                    'candidate_count': len(candidates),
                    'duplicate_count': sum(1 for r in results if r.is_duplicate),
                    'avg_confidence': sum(r.confidence_score for r in results) / len(results) if results else 0.0
                }
            )
            
            return results
    
    async def _verify_batch(
        self,
        batch: List[CandidatePair],
        config: VerificationConfig,
        llm_results: Dict[str, Any]
    ) -> List[DuplicateResult]:
        """
        Verify a batch of candidates.
        
        Args:
            batch: Batch of candidates
            config: Verification configuration
            llm_results: LLM analysis results
            
        Returns:
            Batch verification results
        """
        results = []
        
        for candidate in batch:
            result = await self._verify_single_candidate(candidate, config, llm_results)
            results.append(result)
        
        return results
    
    async def _verify_single_candidate(
        self,
        candidate: CandidatePair,
        config: VerificationConfig,
        llm_results: Dict[str, Any]
    ) -> DuplicateResult:
        """
        Verify a single candidate pair.
        
        Args:
            candidate: Candidate pair
            config: Verification configuration
            llm_results: LLM analysis results
            
        Returns:
            Duplicate result
        """
        # Collect all available signals
        signals = self._collect_signals(candidate, config, llm_results)
        
        # Determine if duplicate based on signals
        is_duplicate, confidence = self._make_duplicate_decision(signals, config)
        
        # Generate evidence
        evidence = self._generate_evidence(candidate, signals, is_duplicate)
        
        # Create result with complete information
        result = DuplicateResult(
            segment1_id=candidate.segment1.id,
            segment2_id=candidate.segment2.id,
            is_duplicate=is_duplicate,
            confidence_score=confidence,
            similarity_score=candidate.similarity_score,
            rerank_score=candidate.rerank_score,
            evidence=evidence,
            detection_timestamp=get_current_timestamp(),
            verification_method="multi_signal",
            # Fill API response fields
            documentId1=candidate.segment1.documentId,
            content1=candidate.segment1.content,
            page1=candidate.segment1.page,
            documentId2=candidate.segment2.documentId,
            content2=candidate.segment2.content,
            page2=candidate.segment2.page
        )
        
        return result
    
    def _collect_signals(
        self,
        candidate: CandidatePair,
        config: VerificationConfig,
        llm_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Collect all available signals for verification.
        
        Args:
            candidate: Candidate pair
            config: Verification configuration
            llm_results: LLM analysis results
            
        Returns:
            Dictionary of signals
        """
        signals = {
            'similarity_score': candidate.similarity_score,
            'retrieval_method': candidate.retrieval_method.value
        }
        
        # Add rerank score if available
        if candidate.rerank_score is not None:
            signals['rerank_score'] = candidate.rerank_score
        
        # Add LLM signals if available
        candidate_key = f"{candidate.segment1.id}_{candidate.segment2.id}"
        if candidate_key in llm_results:
            llm_result = llm_results[candidate_key]
            signals.update({
                'llm_similarity': llm_result.get('similarity_score'),
                'llm_is_duplicate': llm_result.get('is_duplicate'),
                'llm_confidence': llm_result.get('confidence'),
                'llm_reasoning': llm_result.get('reasoning')
            })
        
        # Add structural signals
        signals.update({
            'same_document': candidate.segment1.documentId == candidate.segment2.documentId,
            'same_page': candidate.segment1.page == candidate.segment2.page
        })
        
        # Add content-based signals
        text1 = candidate.segment1.content
        text2 = candidate.segment2.content
        
        signals.update({
            'length_ratio': min(len(text1), len(text2)) / max(len(text1), len(text2)) if max(len(text1), len(text2)) > 0 else 0.0,
            'content_length_1': len(text1),
            'content_length_2': len(text2)
        })
        
        return signals
    
    def _make_duplicate_decision(
        self,
        signals: Dict[str, Any],
        config: VerificationConfig
    ) -> Tuple[bool, float]:
        """
        Make duplicate decision based on collected signals.
        
        Args:
            signals: Collected signals
            config: Verification configuration
            
        Returns:
            Tuple of (is_duplicate, confidence_score)
        """
        votes = []
        confidences = []
        
        # Primary similarity signal
        similarity_score = signals.get('similarity_score', 0.0)
        if similarity_score >= config.similarity_threshold:
            votes.append(True)
            confidences.append(min(1.0, similarity_score * 1.2))
        else:
            votes.append(False)
            confidences.append(max(0.0, 1.0 - similarity_score))
        
        # Rerank signal
        rerank_score = signals.get('rerank_score')
        if rerank_score is not None:
            if rerank_score >= config.rerank_threshold:
                votes.append(True)
                confidences.append(min(1.0, rerank_score * 1.1))
            else:
                votes.append(False)
                confidences.append(max(0.0, 1.0 - rerank_score))
        
        # LLM signal
        llm_is_duplicate = signals.get('llm_is_duplicate')
        llm_confidence = signals.get('llm_confidence')
        if llm_is_duplicate is not None and llm_confidence is not None:
            votes.append(llm_is_duplicate)
            confidences.append(llm_confidence)
        
        # Structural signals (modifiers)
        same_document = signals.get('same_document', False)
        length_ratio = signals.get('length_ratio', 0.0)
        
        # Apply modifiers
        if same_document and similarity_score > 0.5:
            # Same document pairs are more likely to be duplicates
            confidences = [c * 1.1 for c in confidences]
        
        if length_ratio < 0.3:
            # Very different lengths are less likely to be duplicates
            confidences = [c * 0.8 for c in confidences]
        
        # Make final decision
        if config.require_multiple_signals and len(votes) >= 2:
            # Require majority vote
            duplicate_votes = sum(votes)
            is_duplicate = duplicate_votes > len(votes) / 2
        else:
            # Single signal decision
            is_duplicate = votes[0] if votes else False
        
        # Calculate final confidence
        if confidences:
            confidence = sum(confidences) / len(confidences)
            # Apply minimum confidence threshold
            if confidence < config.min_confidence:
                is_duplicate = False
                confidence = max(confidence, 0.1)  # Minimum confidence for rejected pairs
        else:
            confidence = 0.5  # Neutral confidence
        
        return is_duplicate, min(1.0, confidence)
    
    def _generate_evidence(
        self,
        candidate: CandidatePair,
        signals: Dict[str, Any],
        is_duplicate: bool
    ) -> List[str]:
        """
        Generate evidence list for the duplicate decision.
        
        Args:
            candidate: Candidate pair
            signals: Collected signals
            is_duplicate: Duplicate determination
            
        Returns:
            List of evidence strings
        """
        evidence = []
        
        # Similarity evidence
        similarity_score = signals.get('similarity_score', 0.0)
        evidence.append(f"Initial similarity score: {similarity_score:.3f}")
        
        # Rerank evidence
        rerank_score = signals.get('rerank_score')
        if rerank_score is not None:
            evidence.append(f"Rerank score: {rerank_score:.3f}")
        
        # LLM evidence
        llm_reasoning = signals.get('llm_reasoning')
        if llm_reasoning:
            evidence.append(f"LLM analysis: {llm_reasoning}")
        
        # Structural evidence
        if signals.get('same_document'):
            evidence.append("Both segments from same document")
        
        if signals.get('same_page'):
            evidence.append("Both segments from same page")
        
        # Content evidence
        length_ratio = signals.get('length_ratio', 0.0)
        if length_ratio > 0.8:
            evidence.append("Similar content lengths")
        elif length_ratio < 0.5:
            evidence.append("Different content lengths")
        
        # Method evidence
        method = signals.get('retrieval_method', 'unknown')
        evidence.append(f"Retrieved using {method} method")
        
        return evidence
    
    def _apply_statistical_validation(
        self,
        results: List[DuplicateResult],
        config: VerificationConfig
    ) -> List[DuplicateResult]:
        """
        Apply statistical validation to results.
        
        Args:
            results: Initial results
            config: Verification configuration
            
        Returns:
            Statistically validated results
        """
        if not results:
            return results
        
        # Calculate statistics
        similarity_scores = [r.similarity_score for r in results]
        confidence_scores = [r.confidence_score for r in results]
        
        sim_stats = calculate_statistics(similarity_scores)
        conf_stats = calculate_statistics(confidence_scores)
        
        # Identify outliers (very high confidence with low similarity)
        validated_results = []
        
        for result in results:
            # Check for inconsistent results
            if (result.confidence_score > 0.9 and 
                result.similarity_score < sim_stats['mean'] - 2 * sim_stats['std']):
                # High confidence but low similarity - reduce confidence
                adjusted_result = DuplicateResult(
                    segment1_id=result.segment1_id,
                    segment2_id=result.segment2_id,
                    is_duplicate=result.is_duplicate,
                    confidence_score=max(0.5, result.confidence_score * 0.7),
                    similarity_score=result.similarity_score,
                    rerank_score=result.rerank_score,
                    evidence=result.evidence + ["Confidence adjusted due to statistical validation"],
                    detection_timestamp=result.detection_timestamp,
                    verification_method=result.verification_method,
                    # Preserve API response fields
                    documentId1=result.documentId1,
                    content1=result.content1,
                    page1=result.page1,
                    documentId2=result.documentId2,
                    content2=result.content2,
                    page2=result.page2
                )
                validated_results.append(adjusted_result)
            else:
                validated_results.append(result)
        
        logger.debug(f"Applied statistical validation to {len(results)} results")
        return validated_results
    
    def _apply_consistency_checks(
        self,
        results: List[DuplicateResult],
        config: VerificationConfig
    ) -> List[DuplicateResult]:
        """
        Apply consistency checks to results.
        
        Args:
            results: Initial results
            config: Verification configuration
            
        Returns:
            Consistency-checked results
        """
        # Check for transitive consistency
        # If A~B and B~C, then A should be similar to C
        
        # Build similarity graph
        similarity_graph = {}
        for result in results:
            if result.is_duplicate:
                seg1, seg2 = result.segment1_id, result.segment2_id
                
                if seg1 not in similarity_graph:
                    similarity_graph[seg1] = set()
                if seg2 not in similarity_graph:
                    similarity_graph[seg2] = set()
                
                similarity_graph[seg1].add(seg2)
                similarity_graph[seg2].add(seg1)
        
        # For now, just log inconsistencies
        inconsistencies = 0
        for seg_id, similar_segments in similarity_graph.items():
            if len(similar_segments) > 5:  # Segment similar to many others
                inconsistencies += 1
        
        if inconsistencies > 0:
            logger.warning(
                f"Found {inconsistencies} potential consistency issues in similarity results"
            )
        
        logger.debug(f"Applied consistency checks to {len(results)} results")
        return results
    
    def _calibrate_confidence_scores(
        self,
        results: List[DuplicateResult],
        config: VerificationConfig
    ) -> List[DuplicateResult]:
        """
        Calibrate confidence scores based on historical performance.
        
        Args:
            results: Results to calibrate
            config: Verification configuration
            
        Returns:
            Results with calibrated confidence scores
        """
        # Simple calibration: adjust confidence based on similarity distribution
        if not results:
            return results
        
        similarity_scores = [r.similarity_score for r in results]
        stats = calculate_statistics(similarity_scores)
        
        calibrated_results = []
        
        for result in results:
            # Calibrate based on position in distribution
            z_score = (result.similarity_score - stats['mean']) / max(stats['std'], 0.01)
            
            # Adjust confidence based on z-score
            if abs(z_score) > 2:  # Outlier
                calibration_factor = 0.9
            elif abs(z_score) > 1:  # Somewhat unusual
                calibration_factor = 0.95
            else:  # Normal
                calibration_factor = 1.0
            
            calibrated_confidence = result.confidence_score * calibration_factor
            
            calibrated_result = DuplicateResult(
                segment1_id=result.segment1_id,
                segment2_id=result.segment2_id,
                is_duplicate=result.is_duplicate,
                confidence_score=calibrated_confidence,
                similarity_score=result.similarity_score,
                rerank_score=result.rerank_score,
                evidence=result.evidence,
                detection_timestamp=result.detection_timestamp,
                verification_method=result.verification_method,
                # Preserve API response fields
                documentId1=result.documentId1,
                content1=result.content1,
                page1=result.page1,
                documentId2=result.documentId2,
                content2=result.content2,
                page2=result.page2
            )
            
            calibrated_results.append(calibrated_result)
        
        logger.debug(f"Calibrated confidence scores for {len(results)} results")
        return calibrated_results
    
    def validate_results(
        self,
        results: List[DuplicateResult],
        config: VerificationConfig
    ) -> ValidationResult:
        """
        Validate the quality of verification results.
        
        Args:
            results: Results to validate
            config: Verification configuration
            
        Returns:
            Validation result
        """
        if not results:
            return ValidationResult(
                is_valid=False,
                result_count=0,
                duplicate_count=0,
                avg_confidence=0.0,
                min_confidence=0.0,
                max_confidence=0.0,
                issues=["No results to validate"]
            )
        
        # Calculate metrics
        duplicate_count = sum(1 for r in results if r.is_duplicate)
        confidence_scores = [r.confidence_score for r in results]
        
        avg_confidence = sum(confidence_scores) / len(confidence_scores)
        min_confidence = min(confidence_scores)
        max_confidence = max(confidence_scores)
        
        validation = ValidationResult(
            is_valid=True,
            result_count=len(results),
            duplicate_count=duplicate_count,
            avg_confidence=avg_confidence,
            min_confidence=min_confidence,
            max_confidence=max_confidence
        )
        
        # Validate quality thresholds
        low_confidence_count = sum(1 for c in confidence_scores if c < config.min_confidence)
        if low_confidence_count > len(results) * 0.2:  # More than 20% low confidence
            validation.add_issue(f"Too many low-confidence results: {low_confidence_count}/{len(results)}")
        
        # Check duplicate rate
        duplicate_rate = duplicate_count / len(results)
        if duplicate_rate > 0.8:  # More than 80% duplicates seems suspicious
            validation.add_warning(f"High duplicate rate: {duplicate_rate:.2%}")
        elif duplicate_rate < 0.01:  # Less than 1% duplicates might indicate issues
            validation.add_warning(f"Very low duplicate rate: {duplicate_rate:.2%}")
        
        return validation
