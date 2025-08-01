"""
Text Processing Utilities for Prism Document Deduplication Service

This module contains utilities for text processing and manipulation.
"""

import re
import hashlib
from typing import List, Optional


def clean_text(text: str, remove_extra_whitespace: bool = True) -> str:
    """
    Clean and normalize text content.
    
    Args:
        text: Input text to clean
        remove_extra_whitespace: Whether to normalize whitespace
        
    Returns:
        Cleaned text string
        
    Example:
        >>> clean_text("  Hello   world!  \\n\\n")
        "Hello world!"
    """
    if not text:
        return ""
    
    # Remove control characters except newlines and tabs
    text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)
    
    # Normalize unicode
    text = text.encode('utf-8', errors='ignore').decode('utf-8')
    
    if remove_extra_whitespace:
        text = normalize_whitespace(text)
    
    return text.strip()


def normalize_whitespace(text: str) -> str:
    """
    Normalize whitespace in text.
    
    Args:
        text: Input text
        
    Returns:
        Text with normalized whitespace
        
    Example:
        >>> normalize_whitespace("Hello    world\\n\\n\\ntest")
        "Hello world\\ntest"
    """
    # Replace multiple spaces with single space
    text = re.sub(r' +', ' ', text)
    
    # Replace multiple newlines with single newline
    text = re.sub(r'\n+', '\n', text)
    
    # Replace tabs with spaces
    text = text.replace('\t', ' ')
    
    return text


def calculate_text_hash(text: str, algorithm: str = "md5") -> str:
    """
    Calculate hash of text content.
    
    Args:
        text: Text to hash
        algorithm: Hash algorithm to use ('md5', 'sha256')
        
    Returns:
        Hexadecimal hash string
        
    Example:
        >>> calculate_text_hash("Hello world")
        "3e25960a79dbc69b674cd4ec67a72c62"
    """
    if algorithm == "md5":
        hasher = hashlib.md5()
    elif algorithm == "sha256":
        hasher = hashlib.sha256()
    else:
        raise ValueError(f"Unsupported hash algorithm: {algorithm}")
    
    hasher.update(text.encode('utf-8'))
    return hasher.hexdigest()


def extract_sentences(text: str, min_length: int = 10) -> List[str]:
    """
    Extract sentences from text.
    
    Args:
        text: Input text
        min_length: Minimum sentence length in characters
        
    Returns:
        List of sentences
        
    Example:
        >>> extract_sentences("Hello world. This is a test.")
        ["Hello world.", "This is a test."]
    """
    # Simple sentence splitting (can be improved with NLTK or spaCy)
    sentences = re.split(r'[.!?]+', text)
    
    # Clean and filter sentences
    result = []
    for sentence in sentences:
        sentence = sentence.strip()
        if len(sentence) >= min_length:
            result.append(sentence)
    
    return result


def truncate_text(text: str, max_length: int, suffix: str = "...") -> str:
    """
    Truncate text to maximum length.
    
    Args:
        text: Text to truncate
        max_length: Maximum length
        suffix: Suffix to add when truncating
        
    Returns:
        Truncated text
        
    Example:
        >>> truncate_text("This is a long text", 10)
        "This is..."
    """
    if len(text) <= max_length:
        return text
    
    truncate_length = max_length - len(suffix)
    if truncate_length <= 0:
        return suffix[:max_length]
    
    return text[:truncate_length] + suffix


def remove_stopwords(text: str, stopwords: Optional[List[str]] = None) -> str:
    """
    Remove common stopwords from text.
    
    Args:
        text: Input text
        stopwords: List of stopwords to remove
        
    Returns:
        Text with stopwords removed
    """
    if stopwords is None:
        # Basic English stopwords
        stopwords_set = {
            'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
            'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
            'to', 'was', 'were', 'will', 'with', 'the', 'this', 'but', 'they',
            'have', 'had', 'what', 'said', 'each', 'which', 'their', 'time',
            'if', 'up', 'out', 'many', 'then', 'them', 'these', 'so', 'some'
        }
    else:
        stopwords_set = set(stopwords)
    
    words = text.split()
    filtered_words = [word for word in words if word.lower() not in stopwords_set]
    return ' '.join(filtered_words)


def count_tokens(text: str, method: str = "simple") -> int:
    """
    Count tokens in text.
    
    Args:
        text: Input text
        method: Counting method ('simple' for word count, 'gpt' for GPT-style)
        
    Returns:
        Number of tokens
    """
    if method == "simple":
        return len(text.split())
    elif method == "gpt":
        # Rough approximation: 1 token ≈ 4 characters for English
        return len(text) // 4
    else:
        raise ValueError(f"Unsupported token counting method: {method}")


def find_common_prefixes(text1: str, text2: str, min_length: int = 10) -> List[str]:
    """
    Find common prefixes between two texts.
    
    Args:
        text1: First text
        text2: Second text
        min_length: Minimum prefix length
        
    Returns:
        List of common prefixes
    """
    words1 = text1.split()
    words2 = text2.split()
    
    prefixes = []
    i = 0
    while i < min(len(words1), len(words2)):
        if words1[i] == words2[i]:
            # Found matching word, look for longer prefix
            j = i + 1
            while j < min(len(words1), len(words2)) and words1[j] == words2[j]:
                j += 1
            
            prefix = ' '.join(words1[i:j])
            if len(prefix) >= min_length:
                prefixes.append(prefix)
            
            i = j
        else:
            i += 1
    
    return prefixes


def calculate_text_similarity(text1: str, text2: str, method: str = "jaccard") -> float:
    """
    Calculate similarity between two texts using simple metrics.
    
    Args:
        text1: First text
        text2: Second text
        method: Similarity method ('jaccard', 'overlap')
        
    Returns:
        Similarity score between 0 and 1
    """
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    
    if method == "jaccard":
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        return intersection / union if union > 0 else 0.0
    
    elif method == "overlap":
        intersection = len(words1.intersection(words2))
        min_size = min(len(words1), len(words2))
        return intersection / min_size if min_size > 0 else 0.0
    
    else:
        raise ValueError(f"Unsupported similarity method: {method}")
