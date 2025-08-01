# Prism Document Deduplication Service - AI Coding Instructions

## AI Agent Workflow

**Always follow this 3-step process:**

1. **Repeat & Understand**: First, clearly restate the user's requirements to confirm understanding
2. **Generate**: Implement the solution following the technical patterns below
3. **Verify**: Review the generated code/content against requirements and project conventions

**Critical Guidelines:**
- **Strict Logic Verification**: After generating code, thoroughly check for logical errors, edge cases, and consistency with existing patterns
- **Ask for Requirements**: If you need additional information (API keys, credentials, configuration details, clarifications), explicitly ask the user
- **Fact-Based Development**: Only implement features and patterns that exist in the codebase. Never hallucinate or assume functionality that isn't documented or present.
- **VENV Activation**: Always run `conda activate prism` before executing any commands to ensure the correct environment is used.

## System Architecture Overview

Prism is a **hybrid-pipeline document deduplication service** built with FastAPI, implementing a **strategy-driven architecture** with multiple processing modes (default, fast, robust). The system uses a **progressive filtering approach**: chunking → vector retrieval → reranking → LLM verification → source validation.

### Core Design Patterns

**Strategy Pattern**: Three execution strategies in `src/orchestration/strategies/`
- `DefaultStrategy`: Complete pipeline (chunking → ANN retrieval → reranking → LLM verification)
- `FastStrategy`: Direct LLM analysis (bypasses chunking/retrieval for speed)
- `RobustStrategy`: Parallel execution of both approaches with result merging

**Service Interface Pattern**: All core services implement interfaces (IChunkingService, IRetrievalService, etc.) in `src/core/*/` for dependency injection and testing

**Fallback Chain**: Each processing stage has intelligent fallbacks:
- Semantic chunking → fixed-size chunking (quality check failure)
- ANN retrieval → matrix calculation (insufficient candidates)
- Pipeline processing → direct LLM analysis (pipeline failures)

## Development Workflow

### Phase-Based Development (12 weeks)
- **Phase 1-2** (Weeks 1-2): Infrastructure, data models, config (`src/models/`, `src/config/`)
- **Phase 2** (Weeks 3-6): Core modules in dependency order: embedding → chunking → retrieval → reranking → LLM → verification
- **Phase 3** (Weeks 7-8): API layer (`src/api/v2/`) and orchestration (`src/orchestration/`)
- **Phase 4-5** (Weeks 9-12): Integration, monitoring, security, production deployment

### Dependency-First Development
Always develop in dependency order:
1. Base models and utilities
2. Embedding generation (foundation for all retrieval)
3. Chunking (depends on models)
4. Retrieval (depends on embedding + chunking)
5. Reranking → LLM → Verification
6. Strategy orchestration → API layer

### MVP-First Principle
**Always implement Minimum Viable Product (MVP) first**:
- Start with simplest working version before adding complexity
- Fixed-size chunking before semantic chunking
- Basic similarity calculation before advanced reranking
- Single strategy before multiple strategies
- Core functionality before monitoring/security

### Staged Dependencies
Use **phase-specific requirements files**:
```bash
# Phase 1: Basic infrastructure
pip install -r requirements-base.txt

# Phase 2: Core ML components  
pip install -r requirements-stage2.txt

# Production: Full stack
pip install -r requirements.txt
```

## Key Technical Patterns

### Data Models (src/models/)
All models use **strict typing** with Pydantic. Core flow: `DocumentInput` → `TextSegment` → `CandidatePair` → `DuplicateResult`

```python
# Always use string documentId (not int) for consistency
DocumentInput(documentId="doc_001", content="...")

# TextSegment IDs follow pattern: {documentId}_{chunkId}
segment.id = f"{segment.documentId}_{segment.chunkId}"
```

### Async Patterns
All core services are **async-first** for external API calls:

```python
# API retry pattern with exponential backoff
async def api_call_with_retry(func: Callable, max_retries: int = 3, delay: float = 1.0):
    for attempt in range(max_retries):
        try:
            return await func()
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(delay * (2 ** attempt))
```

### Error Handling Strategy
**Graceful degradation** at each pipeline stage:
- Validate inputs → 400 Bad Request
- External API failures → retry with backoff → fallback processing
- Processing timeouts → 408 Timeout
- Internal errors → structured logging → 500 Server Error

### Testing Approach

**Test-Driven Development** with specific patterns:

```python
# Unit tests: Mock external dependencies
@patch('src.core.llm.openai_client.chat.completions.create')
def test_llm_service_with_mock(mock_openai):
    mock_openai.return_value.choices[0].message.content = '{"is_duplicate": true, "score": 0.95}'
    # Test implementation...

# Integration tests: Test component interactions
@pytest.mark.asyncio
async def test_complete_pipeline():
    # Test full document flow through multiple services

# Performance tests: Specific timing requirements
@pytest.mark.performance  
def test_chunking_performance():
    # Must complete within 10s for 1000 documents
    assert processing_time < 10.0
```

## Project-Specific Conventions

### Module Organization
- `src/core/*/` - Processing pipeline modules (chunking, retrieval, reranking, llm, verification)
- `src/orchestration/strategies/` - Strategy implementations
- `src/api/v2/` - FastAPI routes and request handling
- `tests/{unit,integration,performance}/` - Test hierarchy

### Configuration Management
Environment-based config in `src/config/`:
- Development: ChromaDB for vector storage
- Production: Milvus for vector storage  
- All API keys passed at runtime (not stored in config)

### Logging Standards
**Structured JSON logging** with request tracing:
```python
{
    "request_id": "req_123456",
    "endpoint": "/api/v2/analyze",
    "strategy": "default",
    "processing_time": 12.34,
    "performance": {
        "chunking_time": 2.1,
        "retrieval_time": 3.5,
        "llm_time": 5.0
    }
}
```

### Performance Requirements
- **Default strategy**: < 30s response time
- **Fast strategy**: < 10s response time  
- **Throughput**: > 10 requests/min
- **Memory**: < 2GB peak usage
- **Test coverage**: > 90% for core modules

## Common Commands

```bash
# Development workflow
source venv/bin/activate
pip install -r requirements-base.txt  # Phase 1
pytest tests/unit/ -v                # Unit tests
black src/ tests/                    # Formatting
mypy src/                           # Type checking

# Testing
pytest tests/ -k "test_chunking" -v  # Specific tests  
pytest --cov=src tests/             # Coverage report
pytest tests/performance/           # Performance tests

# API testing (Phase 3+)
uvicorn src.api.main:app --reload   # Dev server
curl -X POST "http://localhost:8000/api/v2/analyze?mode=fast" \
  -H "Content-Type: application/json" \
  -d '{"documents": [...]}'
```

When implementing, always consider the **fallback chains** and **error recovery patterns** that make this system robust. Each component should gracefully handle failures and provide alternative processing paths.
