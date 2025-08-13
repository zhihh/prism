"""
Main API routes for Prism Document Deduplication Service

This module provides the main FastAPI application and routes.
"""

from fastapi import FastAPI, HTTPException, status, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import Dict, Any
import asyncio
from contextlib import asynccontextmanager

from src.models.api_models import AnalysisRequest, AnalysisResponse, APIResponse, ProcessingMode, PerformanceMetrics
from src.orchestration.strategies import StrategyFactory, create_strategy
from src.utils.logging_utils import get_logger, log_performance, setup_logging
from src.utils.time_utils import get_current_timestamp
from src.utils.validation_utils import validate_analysis_request

# Initialize logging
setup_logging(level="INFO", format_type="text")
logger = get_logger(__name__)   # __name__ will be 'src.api.v2.main'


@asynccontextmanager    # FastAPI lifespan manager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("Starting Prism Document Deduplication Service")
    yield   # Application is running
    # Shutdown
    logger.info("Shutting down Prism Document Deduplication Service")


# Create FastAPI application
app = FastAPI(
    title="Prism Document Deduplication Service",
    description="Advanced document deduplication using hybrid semantic analysis",
    version="2.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Root endpoint providing service information."""
    return {
        "service": "Prism Document Deduplication Service",
        "version": "2.0.0",
        "status": "running",
        "timestamp": get_current_timestamp(),
        "available_modes": [mode.value for mode in StrategyFactory.get_available_modes()]
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": get_current_timestamp(),
        "service": "prism-deduplication"
    }


@app.get("/api/v2/modes")
async def get_processing_modes():
    """Get available processing modes and their descriptions."""
    modes = []
    for mode in StrategyFactory.get_available_modes():
        modes.append({
            "mode": mode.value,
            "description": StrategyFactory.get_mode_description(mode)
        })
    
    return APIResponse(
        success=True,
        data=modes,
        message="Available processing modes retrieved successfully",
        processing_time=0.0
    )


# 💡Core API endpoint for document analysis
@app.post("/api/v2/analyze", response_model=APIResponse[AnalysisResponse])
async def analyze_documents(request: AnalysisRequest):
    """
    Analyze documents for duplicates using the specified processing mode.
    
    Args:
        request: Analysis request with documents and configuration
        
    Returns:
        Analysis response with duplicate results
    """
    request_id = f"req_{hash(str(request.documents))}"
    
    with log_performance(
        operation_name="analyze_documents",
        request_id=request_id,
        extra_data={
            'request_id': request_id,
            'document_count': len(request.documents),
            'processing_mode': request.processing_mode.value
        }
    ):
        try:
            # Validate request
            try:
                validate_analysis_request(request)
            except Exception as validation_error:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Request validation failed: {str(validation_error)}"
                )
            
            logger.info(
                f"Starting document analysis",
                extra={
                    'request_id': request_id,
                    'document_count': len(request.documents),
                    'processing_mode': request.processing_mode.value
                }
            )   
            
            # Create strategy based on processing mode
            strategy = create_strategy(request.processing_mode)
            
            # Process documents
            result = await strategy.process(request)    # await means this can be async
            
            if not result.success:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Processing failed: {result.error_message}"
                )
            
            # Convert to API response format
            duplicates = []
            for dup_result in result.duplicate_results:
                if dup_result.is_duplicate:
                    # Find the original segments to get content
                    # For now, create a simplified duplicate output
                    # Ensure score is within valid range [0.0, 1.0]
                    score = min(1.0, max(0.0, dup_result.similarity_score))
                    
                    duplicate = {
                        "documentId1": dup_result.documentId1 or "unknown",
                        "page1": dup_result.page1,
                        "content1": dup_result.content1 or "content not available",
                        "documentId2": dup_result.documentId2 or "unknown", 
                        "page2": dup_result.page2,
                        "content2": dup_result.content2 or "content not available",
                        "score": round(score, 6),  # Round to 6 decimal places to avoid precision issues
                        "reason": dup_result.reason or "Similarity analysis"
                    }
                    duplicates.append(duplicate)
            
            # Create analysis response
            performance_metrics = PerformanceMetrics(
                total_processing_time=result.processing_time,
                final_duplicates=len(duplicates)
            )
            
            analysis_response = AnalysisResponse(
                success=True,
                message=f"Analysis completed successfully. Found {len(duplicates)} duplicate pairs.",
                request_id=request_id,
                data=duplicates,
                performance=performance_metrics,
                strategy_used=result.processing_mode.value
            )
            
            logger.info(
                f"Document analysis completed successfully",
                extra={
                    'request_id': request_id,
                    'processing_time': result.processing_time,
                    'duplicate_count': len(duplicates),
                    'success': True
                }
            )
            
            return APIResponse(
                success=True,
                data=analysis_response,
                message=f"Analysis completed successfully. Found {len(duplicates)} duplicate pairs.",
                processing_time=result.processing_time
            )
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(
                f"Unexpected error during document analysis: {e}",
                extra={'request_id': request_id, 'error_type': type(e).__name__},
                exc_info=True
            )
            
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Internal server error: {str(e)}"
            )


@app.post("/api/v2/analyze/fast")
async def analyze_documents_fast(request: AnalysisRequest):
    """
    Analyze documents using fast processing mode (convenience endpoint).
    
    Args:
        request: Analysis request
        
    Returns:
        Analysis response
    """
    # Override processing mode to FAST
    # It means that whatever processing mode is set in the request, it will be overridden to FAST
    request.processing_mode = ProcessingMode.FAST
    return await analyze_documents(request)


@app.post("/api/v2/analyze/robust")
async def analyze_documents_robust(request: AnalysisRequest):
    """
    Analyze documents using robust processing mode (convenience endpoint).
    
    Args:
        request: Analysis request
        
    Returns:
        Analysis response
    """
    # Override processing mode to ROBUST
    request.processing_mode = ProcessingMode.ROBUST
    return await analyze_documents(request)


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions with consistent error format."""
    return JSONResponse(
        status_code=exc.status_code,
        content=APIResponse(
            success=False,
            data=None,
            message=exc.detail,
            processing_time=0.0,
            error_code=str(exc.status_code)
        ).dict()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions with consistent error format."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=APIResponse(
            success=False,
            data=None,
            message="Internal server error",
            processing_time=0.0,
            error_code="500"
        ).dict()
    )


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "src.api.v2.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
