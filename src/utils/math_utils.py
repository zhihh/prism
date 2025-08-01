"""
Mathematical Utilities for Prism Document Deduplication Service

This module contains mathematical functions for similarity calculations and statistics.
"""

from typing import List, Tuple, Dict, Any, Optional
import math


def cosine_similarity(vector1: List[float], vector2: List[float]) -> float:
    """
    Calculate cosine similarity between two vectors.
    
    Args:
        vector1: First vector
        vector2: Second vector
        
    Returns:
        Cosine similarity score between -1 and 1
        
    Raises:
        ValueError: If vectors have different lengths
        
    Example:
        >>> cosine_similarity([1, 0, 1], [1, 1, 0])
        0.5
    """
    if len(vector1) != len(vector2):
        raise ValueError("Vectors must have the same length")
    
    if not vector1 or not vector2:
        return 0.0
    
    # Calculate dot product
    dot_product = sum(a * b for a, b in zip(vector1, vector2))
    
    # Calculate magnitudes
    magnitude1 = math.sqrt(sum(a * a for a in vector1))
    magnitude2 = math.sqrt(sum(b * b for b in vector2))
    
    # Avoid division by zero
    if magnitude1 == 0.0 or magnitude2 == 0.0:
        return 0.0
    
    return dot_product / (magnitude1 * magnitude2)


def batch_cosine_similarity(
    vectors1: List[List[float]], 
    vectors2: List[List[float]]
) -> List[List[float]]:
    """
    Calculate cosine similarity matrix between two lists of vectors.
    
    Args:
        vectors1: First list of vectors
        vectors2: Second list of vectors
        
    Returns:
        Matrix of similarity scores
        
    Example:
        >>> batch_cosine_similarity([[1, 0], [0, 1]], [[1, 1], [1, 0]])
        [[0.707, 1.0], [0.707, 0.0]]
    """
    result = []
    for v1 in vectors1:
        row = []
        for v2 in vectors2:
            similarity = cosine_similarity(v1, v2)
            row.append(similarity)
        result.append(row)
    return result


def normalize_vector(vector: List[float]) -> List[float]:
    """
    Normalize a vector to unit length.
    
    Args:
        vector: Input vector
        
    Returns:
        Normalized vector
        
    Example:
        >>> normalize_vector([3, 4])
        [0.6, 0.8]
    """
    if not vector:
        return vector
    
    magnitude = math.sqrt(sum(x * x for x in vector))
    
    if magnitude == 0.0:
        return vector
    
    return [x / magnitude for x in vector]


def euclidean_distance(vector1: List[float], vector2: List[float]) -> float:
    """
    Calculate Euclidean distance between two vectors.
    
    Args:
        vector1: First vector
        vector2: Second vector
        
    Returns:
        Euclidean distance
        
    Raises:
        ValueError: If vectors have different lengths
    """
    if len(vector1) != len(vector2):
        raise ValueError("Vectors must have the same length")
    
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(vector1, vector2)))


def manhattan_distance(vector1: List[float], vector2: List[float]) -> float:
    """
    Calculate Manhattan distance between two vectors.
    
    Args:
        vector1: First vector
        vector2: Second vector
        
    Returns:
        Manhattan distance
        
    Raises:
        ValueError: If vectors have different lengths
    """
    if len(vector1) != len(vector2):
        raise ValueError("Vectors must have the same length")
    
    return sum(abs(a - b) for a, b in zip(vector1, vector2))


def calculate_statistics(values: List[float]) -> Dict[str, float]:
    """
    Calculate basic statistics for a list of values.
    
    Args:
        values: List of numerical values
        
    Returns:
        Dictionary containing statistics
        
    Example:
        >>> calculate_statistics([1, 2, 3, 4, 5])
        {'mean': 3.0, 'median': 3.0, 'std': 1.58, 'min': 1, 'max': 5}
    """
    if not values:
        return {
            'count': 0,
            'mean': 0.0,
            'median': 0.0,
            'std': 0.0,
            'min': 0.0,
            'max': 0.0
        }
    
    n = len(values)
    sorted_values = sorted(values)
    
    # Mean
    mean = sum(values) / n
    
    # Median
    if n % 2 == 0:
        median = (sorted_values[n // 2 - 1] + sorted_values[n // 2]) / 2
    else:
        median = sorted_values[n // 2]
    
    # Standard deviation
    variance = sum((x - mean) ** 2 for x in values) / n
    std = math.sqrt(variance)
    
    return {
        'count': n,
        'mean': mean,
        'median': median,
        'std': std,
        'min': min(values),
        'max': max(values)
    }


def pearson_correlation(x_values: List[float], y_values: List[float]) -> float:
    """
    Calculate Pearson correlation coefficient between two lists.
    
    Args:
        x_values: First list of values
        y_values: Second list of values
        
    Returns:
        Correlation coefficient between -1 and 1
        
    Raises:
        ValueError: If lists have different lengths
    """
    if len(x_values) != len(y_values):
        raise ValueError("Lists must have the same length")
    
    if len(x_values) < 2:
        return 0.0
    
    n = len(x_values)
    
    # Calculate means
    mean_x = sum(x_values) / n
    mean_y = sum(y_values) / n
    
    # Calculate numerator and denominators
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(x_values, y_values))
    sum_sq_x = sum((x - mean_x) ** 2 for x in x_values)
    sum_sq_y = sum((y - mean_y) ** 2 for y in y_values)
    
    denominator = math.sqrt(sum_sq_x * sum_sq_y)
    
    if denominator == 0:
        return 0.0
    
    return numerator / denominator


def apply_threshold(scores: List[float], threshold: float) -> List[bool]:
    """
    Apply threshold to similarity scores.
    
    Args:
        scores: List of similarity scores
        threshold: Threshold value
        
    Returns:
        List of boolean values indicating if score meets threshold
    """
    return [score >= threshold for score in scores]


def normalize_scores(scores: List[float], method: str = "min_max") -> List[float]:
    """
    Normalize scores to 0-1 range.
    
    Args:
        scores: List of scores to normalize
        method: Normalization method ('min_max', 'z_score')
        
    Returns:
        Normalized scores
    """
    if not scores:
        return scores
    
    if method == "min_max":
        min_score = min(scores)
        max_score = max(scores)
        
        if min_score == max_score:
            return [0.5] * len(scores)
        
        range_score = max_score - min_score
        return [(score - min_score) / range_score for score in scores]
    
    elif method == "z_score":
        stats = calculate_statistics(scores)
        mean = stats['mean']
        std = stats['std']
        
        if std == 0:
            return [0.5] * len(scores)
        
        # Z-score normalization, then sigmoid to get 0-1 range
        z_scores = [(score - mean) / std for score in scores]
        return [1 / (1 + math.exp(-z)) for z in z_scores]
    
    else:
        raise ValueError(f"Unsupported normalization method: {method}")


def weighted_average(values: List[float], weights: List[float]) -> float:
    """
    Calculate weighted average of values.
    
    Args:
        values: List of values
        weights: List of weights
        
    Returns:
        Weighted average
        
    Raises:
        ValueError: If lists have different lengths
    """
    if len(values) != len(weights):
        raise ValueError("Values and weights must have the same length")
    
    if not values:
        return 0.0
    
    total_weight = sum(weights)
    if total_weight == 0:
        return 0.0
    
    weighted_sum = sum(v * w for v, w in zip(values, weights))
    return weighted_sum / total_weight


def find_outliers(values: List[float], method: str = "iqr", factor: float = 1.5) -> List[int]:
    """
    Find outliers in a list of values.
    
    Args:
        values: List of values
        method: Method to use ('iqr', 'z_score')
        factor: Factor for outlier detection
        
    Returns:
        List of indices of outliers
    """
    if not values:
        return []
    
    outlier_indices = []
    
    if method == "iqr":
        sorted_values = sorted(values)
        n = len(sorted_values)
        
        q1_idx = n // 4
        q3_idx = 3 * n // 4
        
        q1 = sorted_values[q1_idx]
        q3 = sorted_values[q3_idx]
        iqr = q3 - q1
        
        lower_bound = q1 - factor * iqr
        upper_bound = q3 + factor * iqr
        
        for i, value in enumerate(values):
            if value < lower_bound or value > upper_bound:
                outlier_indices.append(i)
    
    elif method == "z_score":
        stats = calculate_statistics(values)
        mean = stats['mean']
        std = stats['std']
        
        if std > 0:
            for i, value in enumerate(values):
                z_score = abs(value - mean) / std
                if z_score > factor:
                    outlier_indices.append(i)
    
    else:
        raise ValueError(f"Unsupported outlier detection method: {method}")
    
    return outlier_indices


def interpolate_missing_values(values: List[Optional[float]], method: str = "linear") -> List[float]:
    """
    Interpolate missing values in a list.
    
    Args:
        values: List with some None values
        method: Interpolation method ('linear', 'forward_fill', 'backward_fill')
        
    Returns:
        List with interpolated values
    """
    if not values:
        return []
    
    result = values.copy()
    
    if method == "linear":
        # Find valid indices
        valid_indices = [i for i, v in enumerate(values) if v is not None]
        
        if not valid_indices:
            return [0.0] * len(values)
        
        # Interpolate between valid values
        for i in range(len(values)):
            if values[i] is None:
                # Find surrounding valid values
                left_idx = None
                right_idx = None
                
                for j in range(i - 1, -1, -1):
                    if values[j] is not None:
                        left_idx = j
                        break
                
                for j in range(i + 1, len(values)):
                    if values[j] is not None:
                        right_idx = j
                        break
                
                if left_idx is not None and right_idx is not None:
                    # Linear interpolation
                    left_val = values[left_idx]
                    right_val = values[right_idx]
                    if left_val is not None and right_val is not None:
                        weight = (i - left_idx) / (right_idx - left_idx)
                        result[i] = left_val + weight * (right_val - left_val)
                    else:
                        result[i] = 0.0
                elif left_idx is not None and values[left_idx] is not None:
                    result[i] = values[left_idx]
                elif right_idx is not None and values[right_idx] is not None:
                    result[i] = values[right_idx]
                else:
                    result[i] = 0.0
    
    elif method == "forward_fill":
        last_valid = None
        for i in range(len(values)):
            if values[i] is not None:
                last_valid = values[i]
            else:
                result[i] = last_valid if last_valid is not None else 0.0
    
    elif method == "backward_fill":
        next_valid = None
        for i in range(len(values) - 1, -1, -1):
            if values[i] is not None:
                next_valid = values[i]
            else:
                result[i] = next_valid if next_valid is not None else 0.0
    
    else:
        raise ValueError(f"Unsupported interpolation method: {method}")
    
    return [v if v is not None else 0.0 for v in result]
