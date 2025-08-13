"""
Basic tests for Prism Document Deduplication Service

Tests core functionality and API endpoints.
"""

import pytest
import asyncio
from fastapi.testclient import TestClient
from src.api.v2.main import app
from src.models.api_models import DocumentInput, AnalysisRequest, ProcessingMode, ModelConfig


client = TestClient(app)


def test_root_endpoint():
    """Test root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "Prism Document Deduplication Service"
    assert "available_modes" in data


def test_health_endpoint():
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


def test_processing_modes_endpoint():
    """Test processing modes endpoint."""
    response = client.get("/api/v2/modes")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert isinstance(data["data"], list)
    assert len(data["data"]) == 3  # DEFAULT, FAST, ROBUST


def test_analyze_documents_endpoint():
    """Test document analysis endpoint."""
    # Create test request
    test_request = {
        "processing_mode": "default",
        "config": {
            "openai_api_key": "test-key"
        },
        "documents": [
            {
                "documentId": "doc1",
                "content": "This is a test document with some content."
            },
            {
                "documentId": "doc2", 
                "content": "This is another test document with similar content."
            }
        ]
    }
    
    response = client.post("/api/v2/analyze", json=test_request)
    assert response.status_code == 200
    
    data = response.json()
    assert data["success"] is True
    assert "data" in data
    
    analysis_data = data["data"]
    assert "request_id" in analysis_data
    assert "performance" in analysis_data
    assert "data" in analysis_data  # duplicate results
    assert isinstance(analysis_data["data"], list)  # duplicates list


def test_fast_analyze_endpoint():
    """Test fast analysis endpoint."""
    test_request = {
        "config": {
            "openai_api_key": "test-key"
        },
        "documents": [
            {
                "documentId": "doc1",
                "content": "Short test document."
            },
            {
                "documentId": "doc2",
                "content": "Another short document."
            }
        ]
    }
    
    response = client.post("/api/v2/analyze/fast", json=test_request)
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_chunking_service():
    """Test chunking service functionality."""
    from src.core.chunking import ChunkingService
    from src.models.api_models import DocumentInput
    
    service = ChunkingService()
    
    documents = [
        DocumentInput(
            documentId="test1",
            content="This is a test document. It has multiple sentences. Each sentence should be processed correctly."
        )
    ]
    
    chunks = service.chunk(documents)
    assert len(chunks) > 0
    assert all(chunk.documentId == "test1" for chunk in chunks)
    assert all(len(chunk.content) > 0 for chunk in chunks)


@pytest.mark.asyncio
async def test_retrieval_service():
    """Test retrieval service functionality."""
    from src.core.retrieval import RetrievalService, MockEmbeddingService, InMemoryVectorStore
    from src.models.processing_models import TextSegment, RetrievalConfig
    
    # Initialize services
    embedding_service = MockEmbeddingService()
    vector_store = InMemoryVectorStore()
    retrieval_service = RetrievalService(embedding_service, vector_store)
    
    # Create test segments
    segments = [
        TextSegment(
            id="seg1",
            documentId="doc1",
            chunk_id=0,
            content="This is the first test segment with some content."
        ),
        TextSegment(
            id="seg2", 
            documentId="doc2",
            chunk_id=0,
            content="This is the second test segment with similar content."
        )
    ]
    
    config = RetrievalConfig()
    candidates = await retrieval_service.retrieve_candidates(segments, config)
    
    assert isinstance(candidates, list)
    # Should find at least one candidate pair
    if len(candidates) > 0:
        assert all(hasattr(c, 'similarity_score') for c in candidates)


@pytest.mark.asyncio
async def test_strategy_factory():
    """Test strategy factory."""
    from src.orchestration.strategies import StrategyFactory
    from src.models.api_models import ProcessingMode
    
    # Test creating each strategy
    for mode in [ProcessingMode.DEFAULT, ProcessingMode.FAST, ProcessingMode.ROBUST]:
        strategy = StrategyFactory.create_strategy(mode)
        assert strategy is not None
        assert hasattr(strategy, 'process')
    
    # Test available modes
    modes = StrategyFactory.get_available_modes()
    assert len(modes) == 3
    
    # Test mode descriptions
    for mode in modes:
        description = StrategyFactory.get_mode_description(mode)
        assert isinstance(description, str)
        assert len(description) > 0


def test_invalid_request():
    """Test handling of invalid requests."""
    # Test empty documents
    invalid_request = {
        "config": {"embedding_api_key": "test"},
        "documents": []
    }
    
    response = client.post("/api/v2/analyze", json=invalid_request)
    assert response.status_code == 422  # Validation error
    
    # Test missing content
    invalid_request2 = {
        "config": {"embedding_api_key": "test"},
        "documents": [
            {"documentId": "doc1", "content": ""}
        ]
    }
    
    response = client.post("/api/v2/analyze", json=invalid_request2)
    assert response.status_code == 422


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
