# Prism 文档查重服务开发指南

## 1. 开发概述

### 1.1. 开发原则

- **依赖优先**: 先开发被依赖的基础模块，后开发依赖其他模块的高层模块
- **MVP优先**: 先实现最小可用版本(MVP)，再逐步完善功能
- **测试驱动**: 每个模块开发完成后立即进行单元测试
- **渐进增强**: 基础功能稳定后再添加监控、安全等增强功能

### 1.2. 技术栈选择

- **后端框架**: FastAPI (异步支持，自动API文档)
- **数据验证**: Pydantic (类型安全，数据验证)
- **向量数据库**: ChromaDB (开发), Milvus (生产)
- **LLM集成**: OpenAI API, LangChain
- **重排模型**: HuggingFace Transformers
- **监控**: Prometheus + Grafana
- **容器化**: Docker + Docker Compose
- **测试**: pytest, pytest-asyncio

## 2. 开发阶段规划

### 阶段1: 基础设施 (Week 1-2)

**目标**: 建立项目基础，数据模型，配置管理

### 阶段2: 核心处理模块 (Week 3-6)

**目标**: 实现核心查重算法和处理流程

### 阶段3: API层和策略编排 (Week 7-8)

**目标**: 实现完整的API接口和策略编排

### 阶段4: 系统集成和测试 (Week 9-10)

**目标**: 集成测试，性能优化，基本部署

### 阶段5: 监控和安全增强 (Week 11-12)

**目标**: 添加监控指标，安全功能，生产就绪

## 3. 详细开发计划

---

## 阶段1: 基础设施 (Week 1-2)

### 1.1 项目初始化 (Day 1-2)

#### 开发内容:
```bash
# 项目结构
Prism/
├── requirements.txt
├── pyproject.toml
├── README.md
├── .env.example
├── .gitignore
└── src/
    └── __init__.py
```

#### 任务清单:
- [ ] 创建 Python 虚拟环境
- [ ] 配置项目依赖 (requirements.txt)
- [ ] 设置开发工具配置 (black, flake8, mypy)
- [ ] 创建基础 Docker 配置
- [ ] Git 仓库初始化和 .gitignore

#### 关键文件:

**requirements-base.txt** (阶段1基础依赖)
```txt
# 核心框架
fastapi==0.104.1
uvicorn==0.24.0
pydantic==2.5.0
python-dotenv==1.0.0

# 基础工具
numpy==1.24.3

# 测试框架
pytest==7.4.3
pytest-asyncio==0.21.1
httpx==0.25.2
```

**requirements-stage2.txt** (阶段2核心模块依赖)
```txt
# 向量处理
chromadb==0.4.18
scikit-learn==1.3.0

# LLM集成
openai==1.3.0

# 深度学习模型
transformers==4.35.0
torch==2.1.0
```

**requirements.txt** (完整依赖 - 包含所有阶段)
```txt
# 在开发过程中，根据阶段递增添加依赖
-r requirements-base.txt
-r requirements-stage2.txt

# 生产环境额外依赖
prometheus-client==0.18.0
gunicorn==21.2.0
```

### 1.2 数据模型定义 (Day 3-4)

#### 开发内容:
```
src/models/
├── __init__.py
├── base.py
├── api_models.py
├── core_models.py
└── config_models.py
```

#### 核心类图:
```mermaid
classDiagram
    class DocumentInput {
        +int|str documentId
        +Optional[int] page
        +str content
    }
    
    class TextSegment {
        +str id
        +int|str documentId
        +Optional[int] page
        +int chunk_id
        +str content
        +Optional[List[float]] embedding
    }
    
    class DuplicateOutput {
        +int|str documentId1
        +Optional[int] page1
        +str content1
        +int|str documentId2
        +Optional[int] page2
        +str content2
        +str reason
        +float score
    }
    
    class APIResponse {
        +bool success
        +str message
        +Optional[List[DuplicateOutput]] data
        +int total_count
        +float processing_time
    }
    
    DocumentInput --> TextSegment : chunks to
    TextSegment --> DuplicateOutput : compared to
    DuplicateOutput --> APIResponse : contains
```

#### 任务清单:
- [ ] 实现 `src/models/base.py` - 基础模型类
- [ ] 实现 `src/models/api_models.py` - API 请求/响应模型
- [ ] 实现 `src/models/core_models.py` - 核心处理模型
- [ ] 实现 `src/models/config_models.py` - 配置模型
- [ ] 单元测试: `tests/unit/test_models.py`

#### 测试需求:
```python
# 测试用例示例
def test_document_input_validation():
    # 测试必填字段
    # 测试字段类型验证
    # 测试边界条件

def test_text_segment_id_generation():
    # 测试ID生成规则
    # 测试唯一性

def test_api_response_serialization():
    # 测试序列化/反序列化
    # 测试JSON格式
```

### 1.3 配置管理系统 (Day 5-6)

#### 开发内容:
```
src/config/
├── __init__.py
├── settings.py
├── defaults.py
└── validation.py
```

#### 功能需求:
- 环境变量加载
- 默认配置定义
- 参数验证规则
- 配置热重载支持

#### 任务清单:
- [ ] 实现 `src/config/settings.py` - 配置加载器
- [ ] 实现 `src/config/defaults.py` - 默认配置
- [ ] 实现 `src/config/validation.py` - 参数验证
- [ ] 单元测试: `tests/unit/test_config.py`

### 1.4 通用工具模块 (Day 7-8)

#### 开发内容:
```
src/utils/
├── __init__.py
├── text_processing.py
├── math_utils.py
├── timing.py
└── logging.py
```

#### 功能需求:
- 文本预处理工具
- 数学计算工具 (相似度计算等)
- 性能计时装饰器
- 结构化日志配置

#### 任务清单:
- [ ] 实现文本处理工具
- [ ] 实现数学计算工具
- [ ] 实现日志配置
- [ ] 单元测试: `tests/unit/test_utils.py`

#### 关键函数:
```python
# src/utils/text_processing.py
def clean_text(text: str) -> str:
    """文本清理和标准化"""
    
def calculate_cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """计算余弦相似度"""
    
def generate_chunk_id(doc_id: str, page: Optional[int], chunk_idx: int) -> str:
    """生成文本块唯一ID"""
```

---

## 阶段2: 核心处理模块 (Week 3-6)

### 2.1 文档分块模块 (Week 3)

#### 开发内容:
```
src/core/chunking/
├── __init__.py
├── base_chunker.py
├── semantic_chunker.py
├── fixed_size_chunker.py
├── adaptive_chunker.py
└── quality_checker.py
```

#### 类图:
```mermaid
classDiagram
    class BaseChunker {
        <<abstract>>
        +chunk(documents: List[DocumentInput]) List[TextSegment]
        +validate_chunks(chunks: List[TextSegment]) bool
    }
    
    class SemanticChunker {
        +chunk(documents: List[DocumentInput]) List[TextSegment]
        -find_semantic_boundaries(text: str) List[int]
    }
    
    class FixedSizeChunker {
        +chunk_size: int
        +chunk_overlap: int
        +chunk(documents: List[DocumentInput]) List[TextSegment]
    }
    
    class AdaptiveChunker {
        +primary_chunker: BaseChunker
        +fallback_chunker: BaseChunker
        +quality_checker: QualityChecker
        +chunk(documents: List[DocumentInput]) List[TextSegment]
    }
    
    class QualityChecker {
        +check_size_distribution(chunks: List[TextSegment]) bool
        +check_content_validity(chunks: List[TextSegment]) bool
    }
    
    BaseChunker <|-- SemanticChunker
    BaseChunker <|-- FixedSizeChunker
    BaseChunker <|-- AdaptiveChunker
    AdaptiveChunker --> QualityChecker
```

#### 流程图:
```mermaid
flowchart TD
    A[输入文档列表] --> B[自适应分块器]
    B --> C[语义分块]
    C --> D[质量检查]
    D --> E{质量通过?}
    E -->|是| F[返回语义分块结果]
    E -->|否| G[固定大小分块]
    G --> H[返回固定分块结果]
```

#### 任务清单:
- [ ] 实现 `BaseChunker` 抽象基类
- [ ] 实现 `SemanticChunker` (使用 LangChain 的语义分块)
- [ ] 实现 `FixedSizeChunker` (递归字符分割)
- [ ] 实现 `QualityChecker` (分块质量评估)
- [ ] 实现 `AdaptiveChunker` (自适应选择策略)
- [ ] 单元测试: `tests/unit/test_chunking.py`
- [ ] 集成测试: `tests/integration/test_chunking_integration.py`

#### 测试需求:
```python
def test_semantic_chunker():
    # 测试语义分块的正确性
    # 测试边界检测
    # 测试元数据保持

def test_fixed_size_chunker():
    # 测试固定大小分块
    # 测试重叠处理
    # 测试边界情况

def test_adaptive_chunker_fallback():
    # 测试质量检查触发回退
    # 测试策略选择逻辑
```

### 2.2 向量化和检索模块 (Week 4)

#### 开发内容:
```
src/core/retrieval/
├── __init__.py
├── base_retriever.py
├── embedding_generator.py
├── ann_retriever.py
├── matrix_retriever.py
└── vector_store.py
```

#### 依赖关系说明:
**必须先完成**: 数据模型 (TextSegment), 工具模块 (数学计算)
**本模块提供**: 候选对生成能力，为重排序模块提供输入

#### 开发顺序:
1. **Day 1-2**: 实现 `EmbeddingGenerator` (向量生成)
2. **Day 3**: 实现 `VectorStore` (向量存储)
3. **Day 4**: 实现 `ANNRetriever` (基于向量库的召回)
4. **Day 5**: 实现 `MatrixRetriever` (精准矩阵召回)

#### 类图:
```mermaid
classDiagram
    class BaseRetriever {
        <<abstract>>
        +retrieve_candidates(segments: List[TextSegment]) List[Tuple[TextSegment, TextSegment, float]]
    }
    
    class EmbeddingGenerator {
        +model_name: str
        +generate_embeddings(texts: List[str]) List[List[float]]
        +generate_single_embedding(text: str) List[float]
    }
    
    class ANNRetriever {
        +top_k: int
        +vector_store: VectorStore
        +retrieve_candidates(segments: List[TextSegment]) List[Tuple]
    }
    
    class MatrixRetriever {
        +similarity_threshold: float
        +retrieve_candidates(segments: List[TextSegment]) List[Tuple]
        -compute_similarity_matrix(embeddings: List[List[float]]) np.ndarray
    }
    
    class VectorStore {
        +add_segments(segments: List[TextSegment]) None
        +search(query_embedding: List[float], top_k: int) List[Tuple]
        +clear() None
    }
    
    BaseRetriever <|-- ANNRetriever
    BaseRetriever <|-- MatrixRetriever
    ANNRetriever --> VectorStore
    ANNRetriever --> EmbeddingGenerator
    MatrixRetriever --> EmbeddingGenerator
```

#### 任务清单:
- [ ] 实现 `EmbeddingGenerator` (OpenAI embeddings)
- [ ] 实现 `VectorStore` (ChromaDB 封装)
- [ ] 实现 `ANNRetriever` (ANN 召回)
- [ ] 实现 `MatrixRetriever` (精准矩阵召回)
- [ ] 单元测试: `tests/unit/test_retrieval.py`
- [ ] 性能测试: `tests/performance/test_retrieval_performance.py`

#### 测试需求:
```python
def test_embedding_generation():
    # 测试向量生成质量
    # 测试批处理效率
    # 测试错误处理

def test_ann_retrieval_accuracy():
    # 测试 Top-K 召回准确性
    # 测试相似度阈值
    # 测试性能指标

def test_matrix_retrieval_completeness():
    # 测试完整召回
    # 测试相似度计算精度
    # 测试内存使用
```

### 2.3 重排序模块 (Week 5)

#### 开发内容:
```
src/core/reranking/
├── __init__.py
├── base_reranker.py
├── cross_encoder_reranker.py
├── score_normalizer.py
└── candidate_filter.py
```

#### 流程图:
```mermaid
flowchart TD
    A[候选对列表] --> B[Cross-Encoder重排]
    B --> C[分数标准化]
    C --> D[阈值过滤]
    D --> E[返回精排后候选对]
```

#### 任务清单:
- [ ] 实现 `CrossEncoderReranker` (使用 HuggingFace 模型)
- [ ] 实现分数标准化和阈值过滤
- [ ] 批处理优化 (提高推理效率)
- [ ] 单元测试: `tests/unit/test_reranking.py`

### 2.4 LLM验证模块 (Week 6 Day 1-3)

#### 开发内容:
```
src/core/llm/
├── __init__.py
├── base_llm.py
├── openai_llm.py
├── prompt_templates.py
├── response_parser.py
└── retry_handler.py
```

#### 任务清单:
- [ ] 实现 LLM 调用封装 (支持重试和错误处理)
- [ ] 设计 Prompt 模板
- [ ] 实现响应解析器
- [ ] 单元测试: `tests/unit/test_llm.py`

#### 关键 Prompt 模板:
```python
DUPLICATE_ANALYSIS_PROMPT = """
请分析以下两个文本片段是否构成重复内容：

文本1: {text1}
文本2: {text2}

请按以下格式返回分析结果：
{{
    "is_duplicate": true/false,
    "score": 0.0-1.0,
    "reason": "详细的判断理由"
}}
"""
```

### 2.5 溯源验证模块 (Week 6 Day 4-5)

#### 开发内容:
```
src/core/verification/
├── __init__.py
├── base_verifier.py
├── exact_matcher.py
├── fuzzy_matcher.py
└── provenance_verifier.py
```

#### 任务清单:
- [ ] 实现精确字符串匹配
- [ ] 实现模糊匹配 (编辑距离/语义相似度)
- [ ] 实现幻觉检测和内容替换
- [ ] 单元测试: `tests/unit/test_verification.py`

---

## 阶段3: API层和策略编排 (Week 7-8)

### 3.1 策略编排模块 (Week 7)

#### 开发内容:
```
src/orchestration/
├── __init__.py
├── base_strategy.py
├── orchestrator.py
└── strategies/
    ├── __init__.py
    ├── default_strategy.py
    ├── fast_strategy.py
    ├── robust_strategy.py
    └── strategy_factory.py
```

#### 策略流程图:
```mermaid
flowchart TD
    A[API请求] --> B{选择策略}
    
    B -->|default| C[默认策略]
    B -->|fast| D[快速策略]
    B -->|robust| E[稳健策略]
    
    C --> C1[自适应分块]
    C1 --> C2[ANN召回]
    C2 --> C3[重排序]
    C3 --> C4{候选对足够?}
    C4 -->|否| C5[矩阵召回]
    C5 --> C3
    C4 -->|是| C6[LLM验证]
    C6 --> C7{结果足够?}
    C7 -->|否| C8[直接LLM分析]
    C8 --> C9[溯源验证]
    C7 -->|是| C10[合并结果]
    C9 --> C10
    
    D --> D1[直接LLM分析]
    D1 --> D2[溯源验证]
    D2 --> D3[返回结果]
    
    E --> E1[并行: 分块+ANN+矩阵]
    E1 --> E2[重排序]
    E2 --> E3[LLM验证]
    E --> E4[并行: 直接LLM分析]
    E4 --> E5[溯源验证]
    E3 --> E6[合并所有结果]
    E5 --> E6
```

#### 任务清单:
- [ ] 实现 `BaseStrategy` 抽象基类
- [ ] 实现三种策略的具体逻辑
- [ ] 实现 `Orchestrator` 主协调器
- [ ] 实现策略工厂模式
- [ ] 单元测试: `tests/unit/test_strategies.py`
- [ ] 集成测试: `tests/integration/test_orchestration.py`

### 3.2 API层实现 (Week 8)

#### 开发内容:
```
src/api/
├── __init__.py
├── dependencies.py
├── middleware.py
└── v2/
    ├── __init__.py
    ├── endpoints.py
    ├── validators.py
    └── error_handlers.py
```

#### API 端点设计:
```python
@app.post("/api/v2/analyze")
async def analyze_documents(
    request: AnalyzeRequest,
    mode: str = Query("default", regex="^(default|fast|robust)$"),
    orchestrator: Orchestrator = Depends(get_orchestrator)
) -> APIResponse:
    """文档查重分析接口"""
```

#### 任务清单:
- [ ] 实现 FastAPI 应用初始化
- [ ] 实现请求验证和错误处理
- [ ] 实现依赖注入
- [ ] 实现中间件 (日志、性能监控)
- [ ] API 文档自动生成
- [ ] 单元测试: `tests/unit/test_api.py`
- [ ] 集成测试: `tests/integration/test_api_endpoints.py`

---

## 阶段4: 系统集成和测试 (Week 9-10)

### 4.1 端到端集成 (Week 9)

#### 任务清单:
- [ ] 完整流程集成测试
- [ ] 性能基准测试
- [ ] 错误场景测试
- [ ] 负载测试

#### 测试场景:
```python
# 端到端测试示例
async def test_complete_duplicate_analysis():
    # 准备测试文档
    documents = [
        {"documentId": 1, "content": "原始文本..."},
        {"documentId": 2, "content": "相似文本..."}
    ]
    
    # 发送API请求
    response = await client.post("/api/v2/analyze", json={
        "documents": documents,
        "config": test_config
    })
    
    # 验证响应
    assert response.status_code == 200
    result = response.json()
    assert result["success"] is True
    assert len(result["data"]) > 0
```

### 4.2 性能优化 (Week 10 Day 1-3)

#### 优化目标:
- API 响应时间 < 30s (默认策略)
- API 响应时间 < 10s (快速策略)
- 吞吐量 > 10 requests/min
- 内存使用 < 2GB

#### 优化措施:
- [ ] 向量化批处理优化
- [ ] 缓存策略实现
- [ ] 并发处理优化
- [ ] 内存使用优化

### 4.3 基础部署准备 (Week 10 Day 4-5)

#### 开发内容:
```
deployment/docker/
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
└── entrypoint.sh
```

#### 任务清单:
- [ ] 创建 Docker 镜像
- [ ] 配置 docker-compose
- [ ] 环境变量配置
- [ ] 基础部署文档

---

## 阶段5: 监控和安全增强 (Week 11-12)

### 5.1 监控系统 (Week 11)

#### 开发内容:
```
src/monitoring/
├── __init__.py
├── metrics_collector.py
├── performance_tracker.py
├── health_checker.py
└── alerts.py
```

#### 监控指标:
- 请求数量和响应时间
- 错误率和成功率
- 资源使用情况
- 业务指标 (重复检测准确率)

#### 任务清单:
- [ ] 实现 Prometheus 指标收集
- [ ] 实现健康检查端点
- [ ] 配置 Grafana 仪表板
- [ ] 实现告警机制

### 5.2 安全功能 (Week 12)

#### 开发内容:
```
src/security/
├── __init__.py
├── auth.py
├── encryption.py
├── rate_limiter.py
└── data_protection.py
```

#### 安全措施:
- API 密钥管理
- 请求限流
- 数据加密
- 访问日志

#### 任务清单:
- [ ] 实现 API 密钥验证
- [ ] 实现请求限流
- [ ] 实现敏感数据加密
- [ ] 实现安全审计日志

---

## 4. 测试策略

### 4.1 测试层级

#### 单元测试 (每个模块)
- 覆盖率目标: >90%
- 测试框架: pytest
- 模拟依赖: pytest-mock

#### 集成测试 (模块间)
- 核心流程集成
- API 端点集成
- 数据库集成

#### 性能测试
- 负载测试: locust
- 基准测试: pytest-benchmark
- 内存测试: memory_profiler

#### 端到端测试
- 完整用户场景
- 错误处理场景
- 边界条件测试

### 4.2 持续集成

```yaml
# .github/workflows/ci.yml
name: CI/CD Pipeline
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Setup Python
        uses: actions/setup-python@v2
        with:
          python-version: 3.11
      - name: Install dependencies
        run: pip install -r requirements.txt
      - name: Run tests
        run: pytest tests/ --cov=src/ --cov-report=xml
      - name: Upload coverage
        uses: codecov/codecov-action@v1
```

---

## 5. 开发最佳实践

### 5.1 代码规范
- 使用 Black 进行代码格式化
- 使用 flake8 进行代码检查
- 使用 mypy 进行类型检查
- 遵循 PEP 8 编码规范

### 5.2 Git 工作流
- 使用 Git Flow 分支模型
- 每个功能使用 feature 分支
- PR 必须通过 code review
- 自动化测试通过后才能合并

### 5.3 文档要求
- 每个模块必须有 docstring
- 复杂算法需要详细注释
- API 变更需要更新文档
- 维护 CHANGELOG.md

---

## 6. 风险管控

### 6.1 技术风险
- **向量化性能**: 预先进行性能测试，准备降级方案
- **LLM API 依赖**: 实现重试机制和熔断器
- **内存使用**: 监控内存使用，实现分批处理

### 6.2 进度风险
- **每周检查点**: 评估进度，及时调整计划
- **MVP 优先**: 确保核心功能优先完成
- **并行开发**: 合理安排并行任务

### 6.3 质量风险
- **测试驱动**: 每个模块完成后立即测试
- **代码审查**: 关键模块必须进行 peer review
- **性能监控**: 持续监控系统性能指标

---

## 7. 交付物检查清单

### 阶段1 交付物
- [ ] 项目基础结构
- [ ] 数据模型定义
- [ ] 配置管理系统
- [ ] 通用工具模块
- [ ] 单元测试覆盖率 >80%

### 阶段2 交付物
- [ ] 文档分块模块
- [ ] 向量检索模块
- [ ] 重排序模块
- [ ] LLM验证模块
- [ ] 溯源验证模块
- [ ] 集成测试通过

### 阶段3 交付物
- [ ] 策略编排系统
- [ ] 完整 API 接口
- [ ] API 文档
- [ ] 端到端测试通过

### 阶段4 交付物
- [ ] 性能优化完成
- [ ] 基础部署配置
- [ ] 负载测试通过
- [ ] 生产就绪检查

### 阶段5 交付物
- [ ] 监控系统部署
- [ ] 安全功能实现
- [ ] 运维文档
- [ ] 最终验收测试

---

这份开发指南提供了详细的开发路线图，确保项目能够按照依赖顺序逐步构建，从 MVP 到完整功能的渐进式开发。每个阶段都有明确的目标、任务清单和验收标准。
