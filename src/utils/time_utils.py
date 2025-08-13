"""
Time Utilities for Prism Document Deduplication Service

This module contains utilities for time handling and performance measurement.
"""

import time
from datetime import datetime, timezone
from typing import Optional, Dict, Any
from contextlib import contextmanager


def get_current_timestamp() -> str:
    """
    Get current UTC timestamp in ISO format.
    
    Returns:
        ISO formatted timestamp string
        
    Example:
        >>> get_current_timestamp()
        "2025-07-31T10:30:00.123456Z"
    """
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


def format_timestamp(timestamp: datetime, format_str: str = "%Y-%m-%d %H:%M:%S") -> str:
    """
    Format timestamp to string.
    
    Args:
        timestamp: Datetime object to format
        format_str: Format string
        
    Returns:
        Formatted timestamp string
        
    Example:
        >>> dt = datetime(2025, 7, 31, 10, 30, 0)
        >>> format_timestamp(dt)
        "2025-07-31 10:30:00"
    """
    return timestamp.strftime(format_str)


def parse_timestamp(timestamp_str: str) -> datetime:
    """
    Parse ISO timestamp string to datetime object.
    
    Args:
        timestamp_str: ISO formatted timestamp string
        
    Returns:
        Datetime object
        
    Raises:
        ValueError: If timestamp format is invalid
        
    Example:
        >>> parse_timestamp("2025-07-31T10:30:00Z")
        datetime(2025, 7, 31, 10, 30, 0)
    """
    # Handle timezone suffix
    if timestamp_str.endswith('Z'):
        timestamp_str = timestamp_str[:-1] + '+00:00'
    
    try:
        return datetime.fromisoformat(timestamp_str)
    except ValueError as e:
        raise ValueError(f"Invalid timestamp format: {timestamp_str}") from e


def calculate_duration(start_time: str, end_time: str) -> float:
    """
    Calculate duration between two timestamps in seconds.
    
    Args:
        start_time: Start timestamp (ISO format)
        end_time: End timestamp (ISO format)
        
    Returns:
        Duration in seconds
        
    Example:
        >>> calculate_duration("2025-07-31T10:30:00Z", "2025-07-31T10:30:05Z")
        5.0
    """
    start_dt = parse_timestamp(start_time)
    end_dt = parse_timestamp(end_time)
    
    return (end_dt - start_dt).total_seconds()


def duration_to_human_readable(seconds: float) -> str:
    """
    Convert duration in seconds to human readable format.
    
    Args:
        seconds: Duration in seconds
        
    Returns:
        Human readable duration string
        
    Example:
        >>> duration_to_human_readable(125.5)
        "2m 5.5s"
    """
    if seconds < 1:
        return f"{seconds*1000:.1f}ms"
    elif seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        remaining_seconds = seconds % 60
        return f"{minutes}m {remaining_seconds:.1f}s"
    else:
        hours = int(seconds // 3600)
        remaining_minutes = int((seconds % 3600) // 60)
        remaining_seconds = seconds % 60
        return f"{hours}h {remaining_minutes}m {remaining_seconds:.1f}s"


class Timer:
    """
    A context manager and standalone timer for measuring execution time.
    
    Example:
        >>> # As context manager
        >>> with Timer() as t:
        ...     time.sleep(1)
        >>> print(f"Elapsed: {t.elapsed_seconds}")
        
        >>> # As standalone timer
        >>> timer = Timer()
        >>> timer.start()
        >>> time.sleep(1)
        >>> timer.stop()
        >>> print(f"Elapsed: {timer.elapsed_seconds}")
    """
    
    def __init__(self):
        """Initialize timer."""
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
        self._elapsed: Optional[float] = None
    
    def start(self) -> None:
        """Start the timer."""
        self.start_time = time.perf_counter()
        self.end_time = None
        self._elapsed = None
    
    def stop(self) -> float:
        """
        Stop the timer and return elapsed time.
        
        Returns:
            Elapsed time in seconds
        """
        if self.start_time is None:
            raise RuntimeError("Timer not started")
        
        self.end_time = time.perf_counter()
        self._elapsed = self.end_time - self.start_time
        return self._elapsed
    
    @property
    def elapsed_seconds(self) -> float:
        """
        Get elapsed time in seconds.
        
        Returns:
            Elapsed time in seconds
        """
        if self.start_time is None:
            return 0.0
        
        if self.end_time is not None:
            return self._elapsed or 0.0
        else:
            # Timer is still running
            return time.perf_counter() - self.start_time
    
    @property
    def elapsed_ms(self) -> float:
        """Get elapsed time in milliseconds."""
        return self.elapsed_seconds * 1000
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()
    
    def __str__(self) -> str:
        """String representation."""
        return f"Timer(elapsed={duration_to_human_readable(self.elapsed_seconds)})"


@contextmanager
def measure_time(operation_name: str = "operation"):
    """
    Context manager for measuring and logging operation time.
    
    Args:
        operation_name: Name of the operation being measured
        
    Example:
        >>> with measure_time("database_query"):
        ...     time.sleep(0.5)
        # Logs: database_query completed in 500.0ms
    """
    import logging
    logger = logging.getLogger(__name__)
    
    start_time = time.perf_counter()
    try:
        yield
    finally:
        end_time = time.perf_counter()
        elapsed = end_time - start_time
        logger.info(f"{operation_name} completed in {duration_to_human_readable(elapsed)}")


def get_timestamp_for_filename() -> str:
    """
    Get timestamp suitable for use in filenames.
    
    Returns:
        Timestamp string safe for filenames
        
    Example:
        >>> get_timestamp_for_filename()
        "20250731_103000"
    """
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def time_since_epoch() -> float:
    """
    Get current time as seconds since Unix epoch.
    
    Returns:
        Seconds since Unix epoch
    """
    return time.time()


def sleep_with_progress(duration: float, step: float = 1.0, callback=None) -> None:
    """
    Sleep for specified duration with optional progress callback.
    
    Args:
        duration: Total sleep duration in seconds
        step: Progress step interval in seconds
        callback: Optional callback function called at each step
        
    Example:
        >>> def progress(elapsed, total):
        ...     print(f"Progress: {elapsed}/{total}s")
        >>> sleep_with_progress(5.0, 1.0, progress)
    """
    elapsed = 0.0
    while elapsed < duration:
        sleep_time = min(step, duration - elapsed)
        time.sleep(sleep_time)
        elapsed += sleep_time
        
        if callback:
            callback(elapsed, duration)


def rate_limiter(calls_per_second: float):
    """
    Simple rate limiter decorator.
    
    Args:
        calls_per_second: Maximum calls per second
        
    Returns:
        Decorator function
        
    Example:
        >>> @rate_limiter(2.0)  # Max 2 calls per second
        ... def api_call():
        ...     pass
    """
    min_interval = 1.0 / calls_per_second
    last_called = [0.0]
    
    def decorator(func):
        def wrapper(*args, **kwargs):
            now = time.time()
            time_since_last = now - last_called[0]
            
            if time_since_last < min_interval:
                sleep_time = min_interval - time_since_last
                time.sleep(sleep_time)
            
            last_called[0] = time.time()
            return func(*args, **kwargs)
        
        return wrapper
    return decorator


def timeout_after(seconds: float):
    """
    Timeout decorator that raises TimeoutError after specified seconds.
    
    Args:
        seconds: Timeout in seconds
        
    Returns:
        Decorator function
        
    Note:
        This is a simple implementation. For production use, consider
        using asyncio.wait_for() for async functions or signal-based
        timeouts for sync functions.
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            import threading
            import queue
            
            result_queue = queue.Queue()
            exception_queue = queue.Queue()
            
            def target():
                try:
                    result = func(*args, **kwargs)
                    result_queue.put(result)
                except Exception as e:
                    exception_queue.put(e)
            
            thread = threading.Thread(target=target)
            thread.daemon = True
            thread.start()
            thread.join(timeout=seconds)
            
            if thread.is_alive():
                raise TimeoutError(f"Function {func.__name__} timed out after {seconds} seconds")
            
            if not exception_queue.empty():
                raise exception_queue.get()
            
            if not result_queue.empty():
                return result_queue.get()
            
            raise RuntimeError("Function completed but no result available")
        
        return wrapper
    return decorator


class PerformanceMonitor:
    """
    Performance monitoring utility for tracking multiple operations.
    
    Example:
        >>> monitor = PerformanceMonitor()
        >>> with monitor.measure("operation1"):
        ...     time.sleep(0.1)
        >>> with monitor.measure("operation2"):
        ...     time.sleep(0.2)
        >>> print(monitor.get_summary())
    """
    
    def __init__(self):
        """Initialize performance monitor."""
        self.measurements: Dict[str, list] = {}
    
    @contextmanager
    def measure(self, operation_name: str):
        """
        Measure an operation.
        
        Args:
            operation_name: Name of the operation
        """
        start_time = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start_time
            if operation_name not in self.measurements:
                self.measurements[operation_name] = []
            self.measurements[operation_name].append(elapsed)
    
    def get_summary(self) -> Dict[str, Dict[str, float]]:
        """
        Get performance summary.
        
        Returns:
            Dictionary with performance statistics
        """
        summary = {}
        for operation, times in self.measurements.items():
            if times:
                summary[operation] = {
                    "count": len(times),
                    "total": sum(times),
                    "average": sum(times) / len(times),
                    "min": min(times),
                    "max": max(times)
                }
        return summary
    
    def reset(self) -> None:
        """Reset all measurements."""
        self.measurements.clear()
    
    def get_total_time(self) -> float:
        """Get total time across all operations."""
        total = 0.0
        for times in self.measurements.values():
            total += sum(times)
        return total
