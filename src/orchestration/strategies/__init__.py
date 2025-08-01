"""
Strategy Factory for Prism Document Deduplication Service

This module provides a factory for creating processing strategies.
"""

from typing import Union
from src.models.api_models import ProcessingMode
from src.orchestration.strategies.default_strategy import DefaultStrategy
from src.orchestration.strategies.fast_strategy import FastStrategy
from src.orchestration.strategies.robust_strategy import RobustStrategy
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class StrategyFactory:
    """Factory for creating processing strategies based on mode."""
    
    @staticmethod
    def create_strategy(mode: ProcessingMode) -> Union[DefaultStrategy, FastStrategy, RobustStrategy]:
        """
        Create a processing strategy based on the specified mode.
        
        Args:
            mode: Processing mode
            
        Returns:
            Strategy instance
            
        Raises:
            ValueError: If mode is not supported
        """
        if mode == ProcessingMode.DEFAULT:
            logger.info("Creating default strategy")
            return DefaultStrategy()
        
        elif mode == ProcessingMode.FAST:
            logger.info("Creating fast strategy")
            return FastStrategy()
        
        elif mode == ProcessingMode.ROBUST:
            logger.info("Creating robust strategy")
            return RobustStrategy()
        
        else:
            raise ValueError(f"Unsupported processing mode: {mode}")
    
    @staticmethod
    def get_available_modes() -> list[ProcessingMode]:
        """
        Get list of available processing modes.
        
        Returns:
            List of available processing modes
        """
        return [ProcessingMode.DEFAULT, ProcessingMode.FAST, ProcessingMode.ROBUST]
    
    @staticmethod
    def get_mode_description(mode: ProcessingMode) -> str:
        """
        Get description for a processing mode.
        
        Args:
            mode: Processing mode
            
        Returns:
            Mode description
        """
        descriptions = {
            ProcessingMode.DEFAULT: "Balanced approach with complete pipeline (chunking → retrieval → reranking → verification)",
            ProcessingMode.FAST: "Speed-optimized approach with simplified pipeline (basic chunking → retrieval → simple verification)",
            ProcessingMode.ROBUST: "Accuracy-optimized approach with comprehensive pipeline (semantic chunking → retrieval → advanced reranking → LLM analysis → verification)"
        }
        
        return descriptions.get(mode, "Unknown processing mode")


# Convenience function for creating strategies
def create_strategy(mode: ProcessingMode) -> Union[DefaultStrategy, FastStrategy, RobustStrategy]:
    """
    Convenience function to create a strategy.
    
    Args:
        mode: Processing mode
        
    Returns:
        Strategy instance
    """
    return StrategyFactory.create_strategy(mode)
