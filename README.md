# Prism Document Deduplication Service

Advanced document deduplication using hybrid semantic analysis with multiple processing strategies.

## 🚀 Quick Start

### Prerequisites

You need to install the following dependencies:

```bash
pip install numpy pandas scikit-learn nltk fastapi uvicorn pydantic python-dotenv aiohttp chromadb redis pytest pytest-asyncio
```

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd Prism
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Start the development server:
```bash
python run_server.py
```

The service will be available at `http://localhost:8000`

### Quick Test

Run the example client to see the system in action:

```bash
python example_client.py
```

## 📖 Architecture Overview

Prism implements a **hybrid-pipeline document deduplication service** with three processing strategies:

### Processing Strategies

1. **DEFAULT**: Balanced approach with complete pipeline
   - Chunking → Retrieval → Reranking → Verification
   - Good balance of speed and accuracy

2. **FAST**: Speed-optimized approach  
   - Basic chunking → Retrieval → Simple verification
   - Optimized for quick results

3. **ROBUST**: Accuracy-optimized approach
   - Semantic chunking → Retrieval → Advanced reranking → LLM analysis → Verification
   - Maximum accuracy with comprehensive analysis

### Core Components

- **Chunking Service**: Splits documents into manageable segments
- **Retrieval Service**: Finds candidate duplicate pairs using vector similarity
- **Reranking Service**: Refines candidates using multiple similarity features
- **LLM Service**: Optional semantic analysis using language models
- **Verification Service**: Final duplicate determination with confidence scoring

## 🔌 API Usage

### Basic Analysis

```python
import requests

# Analyze documents for duplicates
response = requests.post("http://localhost:8000/api/v2/analyze", json={
    "processing_mode": "default",
    "config": {
        "embedding_api_key": "your-api-key"
    },
    "documents": [
        {
            "documentId": "doc1",
            "content": "Your document content here..."
        },
        {
            "documentId": "doc2", 
            "content": "Another document content..."
        }
    ]
})

result = response.json()
print(f"Found {len(result['data']['duplicates'])} duplicate pairs")
```

### Processing Modes

```python
# Fast processing (speed optimized)
response = requests.post("http://localhost:8000/api/v2/analyze/fast", json=request_data)

# Robust processing (accuracy optimized)  
response = requests.post("http://localhost:8000/api/v2/analyze/robust", json=request_data)
```

### Available Endpoints

- `GET /`: Service information
- `GET /health`: Health check
- `GET /api/v2/modes`: Available processing modes
- `POST /api/v2/analyze`: Main analysis endpoint
- `POST /api/v2/analyze/fast`: Fast analysis
- `POST /api/v2/analyze/robust`: Robust analysis

## 🧪 Testing

Run the test suite:

```bash
pytest tests/ -v
```

Run specific tests:

```bash
pytest tests/test_basic.py -v
```

## 🔧 Configuration

### Environment Variables

- `ENVIRONMENT`: Set to `development` or `production`
- `LOG_LEVEL`: Logging level (default: `info`)

### Model Configuration

Configure different services in your request:

```python
{
    "config": {
        "embedding_api_key": "your-openai-or-other-key",
        "llm_api_key": "your-llm-api-key", 
        "reranker_api_key": "your-reranker-key"
    },
    "tuning_parameters": {
        "similarity_threshold": 0.7,
        "chunk_size": 512,
        "chunk_overlap": 128
    }
}
```

## 📊 Performance

Expected performance characteristics:

- **FAST mode**: < 10 seconds for typical document sets
- **DEFAULT mode**: < 30 seconds for typical document sets  
- **ROBUST mode**: < 60 seconds for typical document sets

Memory usage: < 2GB peak for typical workloads

## 🛠️ Development

### Project Structure

```
src/
├── api/v2/           # FastAPI application and routes
├── core/             # Core processing services
│   ├── chunking/     # Document chunking
│   ├── retrieval/    # Candidate retrieval  
│   ├── reranking/    # Candidate reranking
│   ├── llm/         # LLM integration
│   └── verification/ # Final verification
├── orchestration/    # Processing strategies and coordination
├── models/          # Data models and schemas
├── utils/           # Utility functions
└── config/          # Configuration management

tests/               # Test files
```

### Key Design Patterns

- **Strategy Pattern**: Multiple processing strategies
- **Service Interface Pattern**: All services implement interfaces
- **Fallback Chain**: Graceful degradation at each stage
- **MVP-First**: Start simple, add complexity incrementally

### Adding New Features

1. Implement the service interface
2. Add to orchestration configuration
3. Update strategy implementations
4. Add tests
5. Update API if needed

## 🐛 Troubleshooting

### Common Issues

1. **Import Errors**: Make sure all dependencies are installed
```bash
pip install -r requirements.txt
```

2. **Service Not Starting**: Check if port 8000 is available
```bash
lsof -i :8000
```

3. **Slow Performance**: Use FAST mode for speed, check memory usage

4. **API Key Errors**: Make sure API keys are provided in config

### Logging

Check logs for debugging information:
- All requests are logged with timing information
- Errors include stack traces
- Performance metrics are tracked

## 📝 License

[Add your license information here]

## 🤝 Contributing

[Add contribution guidelines here]
