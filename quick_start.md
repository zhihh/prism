# Prism 开发快速开始指南

## 🚀 快速开始

### 环境要求

- Python 3.11+
- Docker & Docker Compose
- Git
- 8GB+ RAM (推荐)
- OpenAI API Key (用于测试)

### 5分钟快速设置

```bash
# 1. 克隆项目
git clone <your-repo-url>
cd Prism

# 2. 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 3. 安装依赖
pip install -r requirements.txt

# 4. 配置环境变量
cp .env.example .env
# 编辑 .env 文件，添加必要的配置

# 5. 运行测试 (仅当有测试文件时)
# pytest tests/unit/ -v

# 6. 验证Python环境
python -c "import sys; print(f'Python版本: {sys.version}')"
python -c "import pydantic; print('Pydantic已安装')"

# 注意：API服务器将在开发阶段3(Week 7-8)时可用
# 届时使用: uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

### 第一个API调用 (开发完成后可用)

完成开发阶段3后，您可以测试API：

```bash
# 首先启动服务器
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# 然后在新终端中测试API
curl -X POST "http://localhost:8000/api/v2/analyze?mode=fast" \
  -H "Content-Type: application/json" \
  -d '{
    "config": {
      "OPENAI_API_KEY": "your-api-key",
      "CHAT_MODEL_NAME": "gpt-3.5-turbo"
    },
    "documents": [
      {
        "documentId": 1,
        "content": "人工智能正在改变世界。"
      },
      {
        "documentId": 2,
        "content": "AI技术正在改变我们的世界。"
      }
    ]
  }'
```

### 当前阶段可用的验证方法

在API完成之前，您可以通过以下方式验证各个模块：

```python
# 测试数据模型 (阶段1完成后)
from src.models.api_models import DocumentInput
doc = DocumentInput(documentId=1, content="测试内容")
print(f"文档创建成功: {doc.documentId}")

# 测试分块模块 (阶段2.1完成后)
from src.core.chunking import AdaptiveChunker
chunker = AdaptiveChunker()
chunks = chunker.chunk([doc])
print(f"分块成功，生成 {len(chunks)} 个文本块")
```

## 📋 开发检查清单

### 每日开发流程

#### ✅ 开始开发前

- [ ] 拉取最新代码: `git pull origin main`
- [ ] 激活虚拟环境: `source venv/bin/activate`
- [ ] 安装/更新依赖: `pip install -r requirements.txt`
- [ ] 运行快速测试: `pytest tests/unit/test_models.py -v`

#### ✅ 编写代码时

- [ ] 遵循类型提示: 所有函数参数和返回值都要有类型注解
- [ ] 编写文档字符串: 每个类和函数都要有docstring
- [ ] 单元测试优先: 先写测试，再写实现
- [ ] 代码格式化: `black src/ tests/`
- [ ] 代码检查: `flake8 src/ tests/`

#### ✅ 提交代码前

- [ ] 运行完整测试套件: `pytest tests/ -v`
- [ ] 检查测试覆盖率: `pytest --cov=src tests/`
- [ ] 类型检查: `mypy src/`
- [ ] 提交消息格式: `feat/fix/docs: 简短描述`

### 代码规范速查

#### 命名约定

```python
# 类名: PascalCase
class DocumentChunker:
    pass

# 函数/变量名: snake_case
def chunk_documents():
    chunk_size = 512

# 常量: UPPER_SNAKE_CASE
MAX_CHUNK_SIZE = 1024

# 私有成员: 前缀下划线
def _internal_method():
    pass
```

#### 文档字符串模板

```python
def chunk_documents(
    documents: List[DocumentInput], 
    config: ChunkingConfig
) -> List[TextSegment]:
    """
    将文档列表分块为文本片段。
    
    Args:
        documents: 待分块的文档列表
        config: 分块配置参数
        
    Returns:
        文本片段列表，包含元数据和内容
        
    Raises:
        ValidationError: 当文档格式无效时
        ConfigError: 当配置参数无效时
        
    Example:
        >>> docs = [DocumentInput(documentId="doc_001", content="测试")]
        >>> config = ChunkingConfig(chunk_size=512)
        >>> chunks = chunk_documents(docs, config)
        >>> len(chunks) > 0
        True
    """
```

#### 错误处理模板

```python
import logging
from typing import Optional

logger = logging.getLogger(__name__)

async def api_call_with_retry(
    func: Callable,
    max_retries: int = 3,
    delay: float = 1.0
) -> Optional[Any]:
    """API调用重试模板"""
    for attempt in range(max_retries):
        try:
            result = await func()
            return result
        except Exception as e:
            logger.warning(
                f"API调用失败 (尝试 {attempt + 1}/{max_retries}): {e}"
            )
            if attempt == max_retries - 1:
                logger.error(f"API调用最终失败: {e}")
                raise
            await asyncio.sleep(delay * (2 ** attempt))  # 指数退避
    return None
```

## 🧪 测试指南

### 测试文件结构

```bash
tests/
├── unit/                    # 单元测试
│   ├── test_models.py      # 数据模型测试
│   ├── test_chunking.py    # 分块模块测试
│   └── test_utils.py       # 工具函数测试
├── integration/             # 集成测试
│   ├── test_api_endpoints.py
│   └── test_core_pipeline.py
├── performance/             # 性能测试
│   └── test_load.py
└── fixtures/                # 测试数据
    ├── sample_documents.json
    └── expected_results.json
```

### 测试模板

#### 单元测试模板

```python
import pytest
from unittest.mock import Mock, patch
from src.models.api_models import DocumentInput

class TestDocumentInput:
    """DocumentInput模型测试"""
    
    def test_valid_document_creation(self):
        """测试有效文档创建"""
        doc = DocumentInput(
            documentId=1,
            content="测试内容"
        )
        assert doc.documentId == 1
        assert doc.content == "测试内容"
        assert doc.page is None
    
    def test_invalid_document_raises_error(self):
        """测试无效文档抛出错误"""
        with pytest.raises(ValidationError):
            DocumentInput(documentId=1)  # 缺少content
    
    @pytest.mark.parametrize("doc_id,content,expected", [
        (1, "短文本", True),
        (2, "", False),
        (3, "a" * 10000, True),
    ])
    def test_document_validation(self, doc_id, content, expected):
        """参数化测试文档验证"""
        if expected:
            doc = DocumentInput(documentId=doc_id, content=content)
            assert doc.validate()
        else:
            with pytest.raises(ValidationError):
                DocumentInput(documentId=doc_id, content=content)
```

#### 异步测试模板

```python
import pytest
import asyncio

@pytest.mark.asyncio
async def test_async_chunking():
    """测试异步分块功能"""
    chunker = AsyncDocumentChunker()
    documents = [
        DocumentInput(documentId=1, content="测试文档内容")
    ]
    
    chunks = await chunker.chunk(documents)
    
    assert len(chunks) > 0
    assert all(isinstance(chunk, TextSegment) for chunk in chunks)
```

#### Mock测试模板

```python
@patch('src.core.llm.openai_client.chat.completions.create')
def test_llm_service_with_mock(mock_openai):
    """使用Mock测试LLM服务"""
    # 设置Mock返回值
    mock_openai.return_value.choices[0].message.content = """{
        "is_duplicate": true,
        "score": 0.95,
        "reason": "内容高度相似"
    }"""
    
    llm_service = LLMService()
    candidates = [CandidatePair(...)]
    
    results = llm_service.verify_duplicates(candidates)
    
    assert len(results) == 1
    assert results[0].score == 0.95
    mock_openai.assert_called_once()
```

### 性能测试模板

```python
import time
import pytest
from memory_profiler import profile

@pytest.mark.performance
def test_chunking_performance():
    """测试分块性能"""
    documents = generate_large_documents(count=1000)
    chunker = DocumentChunker()
    
    start_time = time.time()
    chunks = chunker.chunk(documents)
    end_time = time.time()
    
    processing_time = end_time - start_time
    assert processing_time < 10.0  # 期望10秒内完成
    assert len(chunks) > 0

@profile
def test_memory_usage():
    """测试内存使用"""
    # 这个函数会生成内存使用报告
    large_documents = generate_large_documents(count=10000)
    process_documents(large_documents)
```

## 🐛 调试指南

### 日志配置

```python
# src/utils/logging.py
import logging
import sys
from pythonjsonlogger import jsonlogger

def setup_logging(level: str = "INFO"):
    """设置结构化日志"""
    logger = logging.getLogger()
    handler = logging.StreamHandler(sys.stdout)
    
    formatter = jsonlogger.JsonFormatter(
        '%(asctime)s %(name)s %(levelname)s %(message)s'
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper()))
    
    return logger
```

### 调试技巧

#### 1. 使用调试装饰器

```python
import functools
import time

def debug_timing(func):
    """调试函数执行时间"""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(f"{func.__name__} 执行时间: {end - start:.2f}s")
        return result
    return wrapper

@debug_timing
def slow_function():
    time.sleep(1)
    return "完成"
```

#### 2. 数据验证调试

```python
def debug_data_flow(data, stage_name: str):
    """调试数据流"""
    print(f"\n=== {stage_name} ===")
    print(f"数据类型: {type(data)}")
    
    if isinstance(data, list):
        print(f"列表长度: {len(data)}")
        if data:
            print(f"第一项类型: {type(data[0])}")
            print(f"第一项内容: {data[0]}")
    
    elif isinstance(data, dict):
        print(f"字典键: {list(data.keys())}")
        
    print("=" * 40)
```

#### 3. API调试

```python
# 使用FastAPI的调试模式
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        debug=True,  # 启用调试模式
        log_level="debug"
    )
```

## 📚 常用命令参考

### 开发命令

```bash
# 代码格式化
black src/ tests/ --line-length 88

# 代码检查
flake8 src/ tests/ --max-line-length 88

# 类型检查
mypy src/ --ignore-missing-imports

# 运行测试
pytest tests/ -v                    # 详细输出
pytest tests/ -x                    # 首次失败时停止
pytest tests/ -k "test_chunking"    # 运行特定测试
pytest tests/ --cov=src             # 生成覆盖率报告

# 性能分析
python -m cProfile -o profile.stats src/main.py
python -c "import pstats; pstats.Stats('profile.stats').sort_stats('cumulative').print_stats(10)"
```

### Docker命令

```bash
# 构建镜像
docker build -t prism:latest .

# 运行容器
docker run -p 8000:8000 -e OPENAI_API_KEY=your-key prism:latest

# 使用docker-compose
docker-compose up -d                # 后台运行
docker-compose logs -f api          # 查看API日志
docker-compose down                 # 停止服务
```

### Git工作流

```bash
# 创建功能分支
git checkout -b feature/chunking-module
git push -u origin feature/chunking-module

# 提交代码
git add .
git commit -m "feat: 实现语义分块功能"
git push

# 合并主分支
git checkout main
git pull origin main
git merge feature/chunking-module
git push origin main

# 删除功能分支
git branch -d feature/chunking-module
git push origin --delete feature/chunking-module
```

## 🔧 故障排除

### 常见问题

#### 1. 依赖安装失败

```bash
# 问题：pip install 失败
# 解决：
pip install --upgrade pip
pip install --no-cache-dir -r requirements.txt

# 如果还有问题，尝试：
pip install -r requirements.txt --force-reinstall
```

#### 2. 内存不足错误

```python
# 问题：大文档处理时内存溢出
# 解决：实现分批处理
def process_documents_in_batches(documents, batch_size=10):
    for i in range(0, len(documents), batch_size):
        batch = documents[i:i + batch_size]
        yield process_batch(batch)
```

#### 3. API超时

```python
# 问题：LLM API调用超时
# 解决：增加超时时间和重试
import httpx

async def call_llm_with_timeout():
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(...)
    return response
```

#### 4. 测试数据库连接

```python
# 问题：向量数据库连接失败
# 解决：健康检查
def check_vector_db_health():
    try:
        collection = chroma_client.get_collection("test")
        return True
    except Exception as e:
        logger.error(f"向量数据库连接失败: {e}")
        return False
```

### 性能优化技巧

#### 1. 向量化批处理

```python
# 批量生成嵌入向量
def batch_generate_embeddings(texts, batch_size=32):
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_embeddings = embedding_model.encode(batch)
        embeddings.extend(batch_embeddings)
    return embeddings
```

#### 2. 缓存策略

```python
from functools import lru_cache
import hashlib

@lru_cache(maxsize=1000)
def cached_similarity_calculation(text1_hash, text2_hash):
    """缓存相似度计算结果"""
    return calculate_similarity(text1_hash, text2_hash)

def get_text_hash(text):
    return hashlib.md5(text.encode()).hexdigest()
```

#### 3. 异步优化

```python
import asyncio
import aiohttp

async def parallel_api_calls(requests):
    """并行API调用"""
    async with aiohttp.ClientSession() as session:
        tasks = [make_api_call(session, req) for req in requests]
        results = await asyncio.gather(*tasks, return_exceptions=True)
    return results
```

这个快速开始指南为开发者提供了所有必要的信息，可以快速上手 Prism 项目的开发工作。
