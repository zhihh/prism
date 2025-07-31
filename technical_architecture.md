# Prism 技术架构深度设计

## 1. 系统架构概览

### 1.1 整体架构图

```mermaid
graph TB
    subgraph "客户端层"
        CLI[命令行工具]
        WEB[Web界面]
        API_CLIENT[API客户端]
    end
    
    subgraph "API Gateway"
        GATEWAY[负载均衡器]
        RATE_LIMIT[限流器]
        AUTH[认证中间件]
    end
    
    subgraph "应用层"
        API[FastAPI应用]
        ORCHESTRATOR[任务编排器]
        STRATEGY[策略管理器]
    end
    
    subgraph "核心服务层"
        CHUNKING[分块服务]
        RETRIEVAL[检索服务]
        RERANKING[重排服务]
        LLM[LLM服务]
        VERIFICATION[验证服务]
    end
    
    subgraph "基础设施层"
        VECTOR_DB[(向量数据库)]
        CACHE[(Redis缓存)]
        MONITOR[监控系统]
        SECURITY[安全服务]
    end
    
    subgraph "外部依赖"
        OPENAI[OpenAI API]
        HF[HuggingFace]
        EMBEDDING[嵌入模型]
    end
    
    CLI --> GATEWAY
    WEB --> GATEWAY
    API_CLIENT --> GATEWAY
    
    GATEWAY --> RATE_LIMIT
    RATE_LIMIT --> AUTH
    AUTH --> API
    
    API --> ORCHESTRATOR
    ORCHESTRATOR --> STRATEGY
    STRATEGY --> CHUNKING
    STRATEGY --> RETRIEVAL
    STRATEGY --> RERANKING
    STRATEGY --> LLM
    STRATEGY --> VERIFICATION
    
    CHUNKING --> VECTOR_DB
    RETRIEVAL --> VECTOR_DB
    RETRIEVAL --> CACHE
    LLM --> OPENAI
    RERANKING --> HF
    
    MONITOR --> API
    SECURITY --> API
```

## 2. 核心组件详细设计

### 2.1 数据模型设计

```mermaid
classDiagram
    class DocumentInput {
        +str documentId
        +Optional[int] page
        +str content
        +Dict[str, Any] metadata
        +validate() bool
    }
    
    class TextSegment {
        +str id
        +str documentId
        +Optional[int] page
        +int chunkId
        +str content
        +Optional[List[float]] embedding
        +Dict[str, Any] metadata
        +int tokenCount
        +generate_id() str
        +calculate_hash() str
    }
    
    class CandidatePair {
        +TextSegment segment1
        +TextSegment segment2
        +float similarity
        +str method
        +Dict[str, Any] metadata
        +calculate_similarity() float
    }
    
    class DuplicateResult {
        +str documentId1
        +Optional[int] page1
        +str content1
        +str documentId2
        +Optional[int] page2
        +str content2
        +float score
        +str reason
        +str method
        +bool verified
        +Dict[str, Any] evidence
    }
    
    class AnalysisRequest {
        +str mode
        +Config config
        +TuningParameters tuningParams
        +List[DocumentInput] documents
        +str requestId
        +validate_request() bool
    }
    
    class AnalysisResponse {
        +bool success
        +str message
        +List[DuplicateResult] data
        +int totalCount
        +float processingTime
        +Dict[str, Any] statistics
        +str requestId
    }
    
    DocumentInput --> TextSegment : chunked_to
    TextSegment --> CandidatePair : paired_in
    CandidatePair --> DuplicateResult : verified_as
    AnalysisRequest --> DocumentInput : contains
    AnalysisResponse --> DuplicateResult : contains
```

### 2.2 核心服务接口设计

```mermaid
classDiagram
    class IChunkingService {
        <<interface>>
        +chunk(documents: List[DocumentInput], config: ChunkingConfig) List[TextSegment]
        +validate_chunks(chunks: List[TextSegment]) ValidationResult
    }
    
    class IRetrievalService {
        <<interface>>
        +retrieve_candidates(segments: List[TextSegment], config: RetrievalConfig) List[CandidatePair]
        +index_segments(segments: List[TextSegment]) bool
        +clear_index() bool
    }
    
    class IRerankingService {
        <<interface>>
        +rerank_candidates(candidates: List[CandidatePair], config: RerankConfig) List[CandidatePair]
        +batch_rerank(candidates: List[CandidatePair]) List[CandidatePair]
    }
    
    class ILLMService {
        <<interface>>
        +verify_duplicates(candidates: List[CandidatePair], config: LLMConfig) List[DuplicateResult]
        +direct_analysis(documents: List[DocumentInput], config: LLMConfig) List[DuplicateResult]
    }
    
    class IVerificationService {
        <<interface>>
        +verify_results(results: List[DuplicateResult], original_docs: List[DocumentInput]) List[DuplicateResult]
        +exact_match(content: str, documents: List[DocumentInput]) Optional[Match]
        +fuzzy_match(content: str, documents: List[DocumentInput], threshold: float) Optional[Match]
    }
    
    class ChunkingService {
        -semantic_chunker: SemanticChunker
        -fixed_chunker: FixedSizeChunker
        -quality_checker: QualityChecker
        +chunk(documents, config) List[TextSegment]
        +validate_chunks(chunks) ValidationResult
    }
    
    class RetrievalService {
        -vector_store: VectorStore
        -embedding_generator: EmbeddingGenerator
        -ann_retriever: ANNRetriever
        -matrix_retriever: MatrixRetriever
        +retrieve_candidates(segments, config) List[CandidatePair]
        +index_segments(segments) bool
    }
    
    IChunkingService <|.. ChunkingService
    IRetrievalService <|.. RetrievalService
    IRerankingService <|.. RerankingService
    ILLMService <|.. LLMService
    IVerificationService <|.. VerificationService
```

## 3. 处理流程设计

### 3.1 默认策略执行流程

```mermaid
sequenceDiagram
    participant Client
    participant API
    participant Orchestrator
    participant Chunking
    participant Retrieval
    participant Reranking
    participant LLM
    participant Verification
    
    Client->>API: POST /api/v2/analyze (mode=default)
    API->>API: 验证请求参数
    API->>Orchestrator: 创建默认策略执行器
    
    Orchestrator->>Chunking: 执行自适应分块
    Chunking->>Chunking: 尝试语义分块
    Chunking->>Chunking: 质量检查
    alt 质量检查失败
        Chunking->>Chunking: 回退到固定大小分块
    end
    Chunking-->>Orchestrator: 返回文本块列表
    
    Orchestrator->>Retrieval: ANN召回
    Retrieval->>Retrieval: 生成向量嵌入
    Retrieval->>Retrieval: 向量数据库检索
    Retrieval-->>Orchestrator: 返回候选对
    
    Orchestrator->>Reranking: 重排序候选对
    Reranking->>Reranking: Cross-Encoder推理
    Reranking-->>Orchestrator: 返回精排候选对
    
    alt 候选对数量不足
        Orchestrator->>Retrieval: 精准矩阵召回
        Retrieval->>Retrieval: 计算相似度矩阵
        Retrieval-->>Orchestrator: 返回补充候选对
        Orchestrator->>Reranking: 重排序补充候选对
        Reranking-->>Orchestrator: 返回合并结果
    end
    
    Orchestrator->>LLM: LLM验证重复内容
    LLM->>LLM: 生成验证提示
    LLM->>LLM: 调用外部LLM API
    LLM->>LLM: 解析验证结果
    LLM-->>Orchestrator: 返回验证结果
    
    alt 验证结果不足
        Orchestrator->>LLM: 直接LLM全文分析
        LLM->>LLM: 全文重复检测
        LLM-->>Orchestrator: 返回全文分析结果
        
        Orchestrator->>Verification: 溯源验证
        Verification->>Verification: 精确匹配检查
        Verification->>Verification: 模糊匹配检查
        Verification-->>Orchestrator: 返回验证结果
    end
    
    Orchestrator->>Orchestrator: 合并所有结果
    Orchestrator-->>API: 返回最终结果
    API-->>Client: HTTP 200 + 分析结果
```

### 3.2 快速策略执行流程

```mermaid
sequenceDiagram
    participant Client
    participant API
    participant Orchestrator
    participant LLM
    participant Verification
    
    Client->>API: POST /api/v2/analyze (mode=fast)
    API->>Orchestrator: 创建快速策略执行器
    
    Orchestrator->>LLM: 直接LLM全文分析
    LLM->>LLM: 构建全文分析提示
    LLM->>LLM: 调用LLM API (大Token消耗)
    LLM->>LLM: 解析重复片段和位置
    LLM-->>Orchestrator: 返回检测结果
    
    Orchestrator->>Verification: 溯源验证所有结果
    Verification->>Verification: 精确匹配验证
    Verification->>Verification: 过滤幻觉内容
    Verification-->>Orchestrator: 返回清洁结果
    
    Orchestrator-->>API: 返回最终结果
    API-->>Client: HTTP 200 + 分析结果
```

### 3.3 稳健策略执行流程

```mermaid
sequenceDiagram
    participant Client
    participant API
    participant Orchestrator
    participant Path1 as 路径1:分块流程
    participant Path2 as 路径2:直接分析
    
    Client->>API: POST /api/v2/analyze (mode=robust)
    API->>Orchestrator: 创建稳健策略执行器
    
    par 并行执行两个路径
        Orchestrator->>Path1: 执行完整分块流程
        Path1->>Path1: 自适应分块
        Path1->>Path1: 并行ANN+矩阵召回
        Path1->>Path1: 重排序所有候选对
        Path1->>Path1: LLM验证
        Path1-->>Orchestrator: 返回路径1结果
    and
        Orchestrator->>Path2: 执行直接LLM分析
        Path2->>Path2: 全文LLM分析
        Path2->>Path2: 溯源验证
        Path2-->>Orchestrator: 返回路径2结果
    end
    
    Orchestrator->>Orchestrator: 合并去重所有结果
    Orchestrator-->>API: 返回最终结果
    API-->>Client: HTTP 200 + 分析结果
```

## 4. 数据流设计

### 4.1 数据处理管道

```mermaid
graph TD
    A[原始文档] --> B[文本预处理]
    B --> C{分块策略选择}
    
    C -->|语义分块| D[语义边界检测]
    C -->|固定分块| E[固定大小切分]
    
    D --> F[质量检查]
    E --> F
    F --> G{质量通过?}
    G -->|否| E
    G -->|是| H[生成TextSegment]
    
    H --> I[向量化]
    I --> J[存储到向量库]
    
    J --> K{召回策略}
    K -->|ANN| L[向量检索]
    K -->|Matrix| M[矩阵计算]
    
    L --> N[候选对生成]
    M --> N
    N --> O[重排序]
    O --> P[LLM验证]
    P --> Q[结果格式化]
    
    Q --> R[最终输出]
```

### 4.2 错误处理流程

```mermaid
graph TD
    A[API请求] --> B{输入验证}
    B -->|失败| C[400 Bad Request]
    B -->|成功| D[处理管道]
    
    D --> E{外部API调用}
    E -->|成功| F[继续处理]
    E -->|失败| G{重试?}
    G -->|是| H[指数退避重试]
    H --> E
    G -->|否| I[降级处理]
    I --> J[降级响应]
    
    F --> K{处理异常}
    K -->|无异常| L[正常返回]
    K -->|有异常| M[错误日志]
    M --> N[500 Server Error]
    
    F --> O{超时检查}
    O -->|未超时| L
    O -->|超时| P[408 Timeout]
```

## 5. 部署架构设计

### 5.1 容器化部署架构

```mermaid
graph TB
    subgraph "负载均衡层"
        LB[Nginx/HAProxy]
    end
    
    subgraph "应用层集群"
        APP1[API Server 1]
        APP2[API Server 2]
        APP3[API Server 3]
    end
    
    subgraph "缓存层"
        REDIS[(Redis Cluster)]
    end
    
    subgraph "数据层"
        VECTOR[(Vector DB)]
        MONITOR[(Monitoring DB)]
    end
    
    subgraph "外部服务"
        OPENAI[OpenAI API]
        HF[HuggingFace Hub]
    end
    
    subgraph "监控层"
        PROMETHEUS[Prometheus]
        GRAFANA[Grafana]
        JAEGER[Jaeger Tracing]
    end
    
    LB --> APP1
    LB --> APP2
    LB --> APP3
    
    APP1 --> REDIS
    APP2 --> REDIS
    APP3 --> REDIS
    
    APP1 --> VECTOR
    APP2 --> VECTOR
    APP3 --> VECTOR
    
    APP1 --> OPENAI
    APP2 --> OPENAI
    APP3 --> OPENAI
    
    PROMETHEUS --> APP1
    PROMETHEUS --> APP2
    PROMETHEUS --> APP3
    
    GRAFANA --> PROMETHEUS
```

### 5.2 Kubernetes 部署配置

```yaml
# deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: prism-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: prism-api
  template:
    metadata:
      labels:
        app: prism-api
    spec:
      containers:
      - name: prism-api
        image: prism:latest
        ports:
        - containerPort: 8000
        env:
        - name: OPENAI_API_KEY
          valueFrom:
            secretKeyRef:
              name: prism-secrets
              key: openai-api-key
        resources:
          requests:
            memory: "1Gi"
            cpu: "500m"
          limits:
            memory: "2Gi"
            cpu: "1000m"
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /ready
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 5
---
apiVersion: v1
kind: Service
metadata:
  name: prism-api-service
spec:
  selector:
    app: prism-api
  ports:
  - protocol: TCP
    port: 80
    targetPort: 8000
  type: LoadBalancer
```

## 6. 监控和可观测性设计

### 6.1 监控指标体系

```mermaid
graph TD
    subgraph "业务指标"
        BM1[重复检测准确率]
        BM2[误报率/漏报率]
        BM3[用户满意度]
    end
    
    subgraph "性能指标"
        PM1[响应时间分布]
        PM2[吞吐量 QPS]
        PM3[并发用户数]
        PM4[Token消耗率]
    end
    
    subgraph "系统指标"
        SM1[CPU/内存使用率]
        SM2[磁盘I/O]
        SM3[网络延迟]
        SM4[错误率]
    end
    
    subgraph "依赖指标"
        DM1[外部API成功率]
        DM2[数据库连接池]
        DM3[缓存命中率]
    end
    
    BM1 --> GRAFANA[Grafana仪表板]
    BM2 --> GRAFANA
    BM3 --> GRAFANA
    
    PM1 --> PROMETHEUS[Prometheus]
    PM2 --> PROMETHEUS
    PM3 --> PROMETHEUS
    PM4 --> PROMETHEUS
    
    SM1 --> PROMETHEUS
    SM2 --> PROMETHEUS
    SM3 --> PROMETHEUS
    SM4 --> PROMETHEUS
    
    DM1 --> PROMETHEUS
    DM2 --> PROMETHEUS
    DM3 --> PROMETHEUS
    
    PROMETHEUS --> GRAFANA
    PROMETHEUS --> ALERTMANAGER[AlertManager]
```

### 6.2 日志设计

```python
# 结构化日志格式
{
    "timestamp": "2025-08-01T10:30:00Z",
    "level": "INFO",
    "service": "prism-api",
    "request_id": "req_123456",
    "user_id": "user_789",
    "endpoint": "/api/v2/analyze",
    "method": "POST",
    "status_code": 200,
    "processing_time": 12.34,
    "document_count": 5,
    "strategy": "default",
    "chunks_generated": 150,
    "candidates_found": 25,
    "duplicates_confirmed": 3,
    "token_usage": {
        "embedding_tokens": 5000,
        "llm_tokens": 12000
    },
    "performance": {
        "chunking_time": 2.1,
        "retrieval_time": 3.5,
        "reranking_time": 1.2,
        "llm_time": 5.0,
        "verification_time": 0.54
    },
    "errors": [],
    "warnings": ["Low candidate count triggered matrix fallback"]
}
```

## 7. 安全架构设计

### 7.1 安全层次架构

```mermaid
graph TB
    subgraph "网络安全层"
        NS1[DDoS防护]
        NS2[WAF防火墙]
        NS3[SSL/TLS加密]
    end
    
    subgraph "API安全层"
        AS1[API密钥认证]
        AS2[JWT令牌]
        AS3[请求限流]
        AS4[输入验证]
    end
    
    subgraph "应用安全层"
        APS1[RBAC权限控制]
        APS2[敏感数据加密]
        APS3[审计日志]
        APS4[安全头设置]
    end
    
    subgraph "数据安全层"
        DS1[数据库加密]
        DS2[传输加密]
        DS3[访问控制]
        DS4[数据脱敏]
    end
    
    NS1 --> AS1
    NS2 --> AS2
    NS3 --> AS3
    
    AS1 --> APS1
    AS2 --> APS2
    AS3 --> APS3
    AS4 --> APS4
    
    APS1 --> DS1
    APS2 --> DS2
    APS3 --> DS3
    APS4 --> DS4
```

### 7.2 数据保护策略

```python
# 数据保护配置
DATA_PROTECTION = {
    "encryption": {
        "algorithm": "AES-256-GCM",
        "key_rotation_days": 90
    },
    "retention": {
        "document_cache": "24h",
        "processing_logs": "30d",
        "audit_logs": "1y"
    },
    "anonymization": {
        "user_data": True,
        "document_metadata": True,
        "request_logs": True
    },
    "compliance": {
        "gdpr": True,
        "ccpa": True,
        "data_residency": "EU"
    }
}
```

这个技术架构深度设计文档提供了系统实现的详细蓝图，包括组件设计、数据流、部署架构、监控和安全等关键方面。开发团队可以根据这个设计进行具体的代码实现。
