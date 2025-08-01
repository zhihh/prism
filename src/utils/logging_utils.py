"""
Logging Utilities for Prism Document Deduplication Service

This module provides structured logging capabilities with request tracking.
"""

import logging
import sys
import json
import uuid
from typing import Dict, Any, Optional
from datetime import datetime
from contextlib import contextmanager
from functools import wraps


def create_request_id() -> str:
    """
    Create a unique request ID.
    
    Returns:
        Unique request ID string
        
    Example:
        >>> create_request_id()
        "req_a1b2c3d4-e5f6-7890-abcd-ef1234567890"
    """
    return f"req_{uuid.uuid4()}"


def setup_logging(
    level: str = "INFO",
    format_type: str = "json",
    include_timestamp: bool = True,
    include_module: bool = True
) -> logging.Logger:
    """
    Set up structured logging for the application.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        format_type: Format type ("json" or "text")
        include_timestamp: Whether to include timestamp
        include_module: Whether to include module name
        
    Returns:
        Configured logger instance
        
    Example:
        >>> logger = setup_logging("DEBUG", "json")
        >>> logger.info("Application started")
    """
    # Remove existing handlers
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Create new handler
    handler = logging.StreamHandler(sys.stdout)
    
    if format_type == "json":
        formatter = JsonFormatter(
            include_timestamp=include_timestamp,
            include_module=include_module
        )
    else:
        format_str = ""
        if include_timestamp:
            format_str += "%(asctime)s "
        if include_module:
            format_str += "%(name)s "
        format_str += "%(levelname)s %(message)s"
        
        formatter = logging.Formatter(format_str)
    
    handler.setFormatter(formatter)
    root_logger.addHandler(handler)
    root_logger.setLevel(getattr(logging, level.upper()))
    
    return root_logger


class JsonFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging."""
    
    def __init__(self, include_timestamp: bool = True, include_module: bool = True):
        """
        Initialize JSON formatter.
        
        Args:
            include_timestamp: Whether to include timestamp
            include_module: Whether to include module name
        """
        super().__init__()
        self.include_timestamp = include_timestamp
        self.include_module = include_module
    
    def format(self, record: logging.LogRecord) -> str:
        """
        Format log record as JSON.
        
        Args:
            record: Log record to format
            
        Returns:
            JSON formatted log string
        """
        log_entry = {
            "level": record.levelname,
            "message": record.getMessage(),
        }
        
        if self.include_timestamp:
            log_entry["timestamp"] = datetime.utcnow().isoformat() + "Z"
        
        if self.include_module:
            log_entry["module"] = record.name
        
        # Add extra fields from log record
        for attr in ['request_id', 'user_id', 'endpoint', 'processing_time', 'performance', 'token_usage', 'error_details']:
            if hasattr(record, attr):
                log_entry[attr] = getattr(record, attr)
        
        # Add exception info if present
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
        
        return json.dumps(log_entry, ensure_ascii=False)


def get_logger(name: str) -> logging.Logger:
    """
    Get logger instance with the specified name.
    
    Args:
        name: Logger name (usually __name__)
        
    Returns:
        Logger instance
        
    Example:
        >>> logger = get_logger(__name__)
        >>> logger.info("Module initialized")
    """
    return logging.getLogger(name)


class RequestContextLogger:
    """Logger that maintains request context across operations."""
    
    def __init__(self, base_logger: logging.Logger, request_id: str, **context):
        """
        Initialize request context logger.
        
        Args:
            base_logger: Base logger instance
            request_id: Request identifier
            **context: Additional context fields
        """
        self.base_logger = base_logger
        self.request_id = request_id
        self.context = context
    
    def _log_with_context(self, level: int, msg: str, **kwargs):
        """Log message with request context."""
        extra = {
            'request_id': self.request_id,
            **self.context,
            **kwargs
        }
        self.base_logger.log(level, msg, extra=extra)
    
    def debug(self, msg: str, **kwargs):
        """Log debug message."""
        self._log_with_context(logging.DEBUG, msg, **kwargs)
    
    def info(self, msg: str, **kwargs):
        """Log info message."""
        self._log_with_context(logging.INFO, msg, **kwargs)
    
    def warning(self, msg: str, **kwargs):
        """Log warning message."""
        self._log_with_context(logging.WARNING, msg, **kwargs)
    
    def error(self, msg: str, **kwargs):
        """Log error message."""
        self._log_with_context(logging.ERROR, msg, **kwargs)
    
    def critical(self, msg: str, **kwargs):
        """Log critical message."""
        self._log_with_context(logging.CRITICAL, msg, **kwargs)


@contextmanager
def log_performance(
    operation_name: str,
    request_id: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
    level: int = logging.INFO,
    include_memory: bool = False,
    extra_data: Optional[Dict[str, Any]] = None
):
    """
    Context manager for logging operation performance.
    
    Args:
        logger: Logger instance to use
        operation_name: Name of the operation
        request_id: Optional request ID
        level: Log level to use
        include_memory: Whether to include memory usage
        
    Example:
        >>> logger = get_logger(__name__)
        >>> with log_performance(logger, "document_processing", "req_123"):
        ...     time.sleep(1)
        # Logs: {"operation": "document_processing", "duration": 1.0, "request_id": "req_123"}
    """
    import time
    
    # Try to import psutil for memory monitoring, but make it optional
    psutil = None
    os = None
    memory_available = False
    
    if include_memory:
        try:
            import psutil  # type: ignore
            import os
            memory_available = True
        except ImportError:
            memory_available = False
            include_memory = False
    
    # Use default logger if none provided
    if logger is None:
        logger = logging.getLogger(__name__)
    
    start_time = time.perf_counter()
    start_memory = None
    
    if include_memory and memory_available and psutil and os:
        process = psutil.Process(os.getpid())
        start_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    try:
        yield
    except Exception as e:
        # Log the error with performance data
        end_time = time.perf_counter()
        duration = end_time - start_time
        
        error_data = {
            'operation': operation_name,
            'duration': round(duration, 3),
            'status': 'error',
            'error': str(e)
        }
        
        if request_id:
            error_data['request_id'] = request_id
        
        if include_memory and start_memory and memory_available and psutil and os:
            process = psutil.Process(os.getpid())
            end_memory = process.memory_info().rss / 1024 / 1024
            error_data['memory_usage'] = {
                'start_mb': round(start_memory, 2),
                'end_mb': round(end_memory, 2),
                'delta_mb': round(end_memory - start_memory, 2)
            }
        
        logger.log(level, f"Operation {operation_name} failed", extra=error_data)
        raise
    else:
        # Log successful completion
        end_time = time.perf_counter()
        duration = end_time - start_time
        
        success_data = {
            'operation': operation_name,
            'duration': round(duration, 3),
            'status': 'success'
        }
        
        if request_id:
            success_data['request_id'] = request_id
        
        if include_memory and start_memory and memory_available and psutil and os:
            process = psutil.Process(os.getpid())
            end_memory = process.memory_info().rss / 1024 / 1024
            success_data['memory_usage'] = {
                'start_mb': round(start_memory, 2),
                'end_mb': round(end_memory, 2),
                'delta_mb': round(end_memory - start_memory, 2)
            }
        
        logger.log(level, f"Operation {operation_name} completed", extra=success_data)


def log_api_request(
    logger: logging.Logger,
    request_id: str,
    method: str,
    endpoint: str,
    user_id: Optional[str] = None,
    **additional_data
):
    """
    Log API request information.
    
    Args:
        logger: Logger instance
        request_id: Request identifier
        method: HTTP method
        endpoint: API endpoint
        user_id: Optional user identifier
        **additional_data: Additional data to log
    """
    request_data = {
        'request_id': request_id,
        'method': method,
        'endpoint': endpoint,
        'event_type': 'api_request'
    }
    
    if user_id:
        request_data['user_id'] = user_id
    
    request_data.update(additional_data)
    
    logger.info("API request received", extra=request_data)


def log_api_response(
    logger: logging.Logger,
    request_id: str,
    status_code: int,
    processing_time: float,
    **additional_data
):
    """
    Log API response information.
    
    Args:
        logger: Logger instance
        request_id: Request identifier
        status_code: HTTP status code
        processing_time: Processing time in seconds
        **additional_data: Additional data to log
    """
    response_data = {
        'request_id': request_id,
        'status_code': status_code,
        'processing_time': round(processing_time, 3),
        'event_type': 'api_response'
    }
    
    response_data.update(additional_data)
    
    if status_code >= 400:
        logger.error("API request failed", extra=response_data)
    else:
        logger.info("API request completed", extra=response_data)


def audit_log(
    logger: logging.Logger,
    action: str,
    resource: str,
    user_id: Optional[str] = None,
    request_id: Optional[str] = None,
    success: bool = True,
    **details
):
    """
    Log audit information for security and compliance.
    
    Args:
        logger: Logger instance
        action: Action performed
        resource: Resource affected
        user_id: User who performed the action
        request_id: Associated request ID
        success: Whether the action was successful
        **details: Additional audit details
    """
    audit_data = {
        'event_type': 'audit',
        'action': action,
        'resource': resource,
        'success': success,
        'timestamp': datetime.utcnow().isoformat() + "Z"
    }
    
    if user_id:
        audit_data['user_id'] = user_id
    
    if request_id:
        audit_data['request_id'] = request_id
    
    audit_data.update(details)
    
    if success:
        logger.info(f"Audit: {action} on {resource}", extra=audit_data)
    else:
        logger.warning(f"Audit: Failed {action} on {resource}", extra=audit_data)


def performance_decorator(
    operation_name: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
    level: int = logging.INFO
):
    """
    Decorator for logging function performance.
    
    Args:
        operation_name: Name of the operation (defaults to function name)
        logger: Logger instance (defaults to function module logger)
        level: Log level to use
        
    Returns:
        Decorator function
        
    Example:
        >>> @performance_decorator("heavy_computation")
        ... def process_data():
        ...     time.sleep(1)
        ...     return "done"
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            nonlocal logger, operation_name
            
            if logger is None:
                logger = logging.getLogger(func.__module__)
            
            if operation_name is None:
                operation_name = func.__name__
            
            # Ensure operation_name is a string
            final_operation_name = operation_name if isinstance(operation_name, str) else func.__name__
            
            with log_performance(final_operation_name, logger=logger, level=level):
                return func(*args, **kwargs)
        
        return wrapper
    return decorator


def configure_third_party_loggers(level: str = "WARNING"):
    """
    Configure third-party library loggers to reduce noise.
    
    Args:
        level: Log level for third-party loggers
    """
    third_party_loggers = [
        'urllib3',
        'requests',
        'httpx',
        'openai',
        'transformers',
        'sentence_transformers',
        'chromadb',
        'pymilvus'
    ]
    
    for logger_name in third_party_loggers:
        logging.getLogger(logger_name).setLevel(getattr(logging, level.upper()))
