# 文档查重服务架构设计

## 1. 概述

### 1.1. 项目目标

本文档旨在详细阐述一个高度灵活、鲁棒且可扩展的文档查重服务的架构设计。该服务旨在通过先进的自然语言处理（NLP）技术和多阶段混合处理管道，为用户提供在**准确率、成本、速度**三者之间可动态取舍的查重解决方案。

### 1.2. 核心设计哲学

* **混合管道 (Hybrid Pipeline)**: 融合多种技术（向量检索、重排模型、大语言模型），实现由粗到精的逐级筛选，最大化效率。
* **策略驱动 (Strategy-Driven)**: 提供多种预设的运行策略（默认、快速、稳健），以适应不同的业务场景和性能要求。
* **智能回退 (Intelligent Fallback)**: 在关键处理节点设置检查点，当结果未达预期时自动触发备用方案，增强系统的鲁棒性和结果质量。
* **配置灵活性 (Configuration Flexibility)**: API接口支持运行时动态传入模型配置和密钥，实现与具体模型的解耦，便于未来升级和维护。

## 2. 系统总体架构

### 2.1. 架构图

```mermaid
graph TD
    subgraph API层 (API Layer)
        A[POST /api/v2/analyze (mode, config, documents)]
    end

    subgraph 编排与策略层 (Orchestration & Strategy Layer)
        B[任务编排器]
        DEF[执行默认策略]
        FAST[执行快速策略]
        ROBUST[执行稳健策略]
        B -- mode: default --> DEF
        B -- mode: fast --> FAST
        B -- mode: robust --> ROBUST
    end

    subgraph 核心处理管道 (Core Processing Pipeline)
        C[0. 自适应分块]
        D[1. 候选对生成]
        subgraph D
            D1[1a. ANN召回]
            D2[1b. 精准矩阵召回]
        end
        E[2. Reranker精排]
        F[3. LLM验证与分析]
        G[Fallback: 直接LLM分析]
        H[4. 溯源验证]
        I[5. 结果格式化与输出]
    end

    A --> B
    
    %% 默认策略流程
    DEF --> C
    C --> D1
    D1 --> E
    E -- 结果过少? --> D2
    D2 --> E
    E -- 合并所有候选对 --> F
    F -- 结果过少? --> G
    G --> H
    F --> I
    H --> I

    %% 快速策略流程
    FAST --> G
    G --> H
    H --> I

    %% 稳健策略流程
    ROBUST --> C
    C --> D1
    C --> D2
    D1 --> E
    D2 --> E
    E --> F
    ROBUST --> G
    G --> H
    F --> I
    H --> I
```

## 3. 核心组件与流程详解

### 3.1. 阶段 0: 自适应分块 (Adaptive Chunking)

* **目的**: 将输入文档内容切分为大小适中、语义完整的文本块（Chunks），这是整个系统的基石。
* **主策略**: 优先使用**语义分块 (Semantic Chunking)**。此方法尝试根据文本的语义连贯性寻找自然的断点，生成更符合逻辑的文本块。
* **质量检查**: 对分块结果进行快速评估，检查指标包括：
  * **尺寸分布**: 是否存在大量过小（如少于10个词）或过大（超出后续模型处理能力）的块。
  * **内容有效性**: 是否存在大量仅由标点、空格或无意义字符组成的块。
* **回退策略**: 若质量检查未通过，系统将自动放弃语义分块结果，并回退至更稳定、兼容性更强的**固定大小重叠分块 (Fixed-size Overlapping)**策略（如使用`RecursiveCharacterTextSplitter`）。
* **元数据处理**: 对于跨页面的分块，其`page`元数据统一记录为该分块**起始内容所在的页面号**，确保来源可追溯。

### 3.2. 阶段 1 & 2: 候选对生成与精排

* **目的**: 从海量文本块中，高效地筛选出少量“高度疑似”重复的候选对，以供后续LLM进行昂贵的精确分析。
* **1a. ANN召回 (Approximate Nearest Neighbor)**:
  * **技术**: 使用向量数据库（如ChromaDB, FAISS）。
  * **流程**: 将所有文本块向量化后存入数据库。对每个块，执行**Top-K**搜索，找出K个最相似的其他块。
  * **优势**: 速度极快，可扩展性强，是处理大规模数据时的首选召回策略。
* **1b. 精准矩阵召回 (Precision Matrix)**:
  * **技术**: 内存中的矩阵运算（如NumPy）。
  * **流程**: 计算任意两个文本块之间的余弦相似度，构建一个完整的相似度矩阵，并筛选出高于预设阈值的配对。
  * **优势**: 能够进行“地毯式”搜索，保证100%的召回率（在阈值之上），但计算量巨大，仅作为回退或特定策略使用。
* **2. Reranker精排 (Cross-Encoder Reranking)**:
  * **技术**: 使用Cross-Encoder模型（如`bge-reranker-large`）。
  * **流程**: 将召回阶段产生的所有候选对送入Reranker模型。该模型会同时分析一对文本，输出一个比向量相似度更精准的相关性分数。系统将过滤掉分数低于预设阈值的配对。
  * **作用**: 作为LLM前的“质检员”，能有效过滤掉大量仅主题相关但非实质重复的“假阳性”候选对，是控制成本的关键。

### 3.3. 阶段 3: LLM验证与分析 (LLM Validation)

* **目的**: 对经过精排的高度疑似重复对进行最终的、权威的判断。
* **流程**: 将每一对候选文本块打包成一个目标明确的提示（Prompt），请求大语言模型（LLM）完成以下任务：
  1. 判断是否构成重复（布尔值）。
  2. 给出一个0到1之间的重复度分数。
  3. 生成详细、可信的判断理由。
* **输出**: 经过LLM确认的、带有丰富分析信息的`DuplicateOutput`对象列表。

### 3.4. Fallback: 直接LLM分析

* **目的**: 作为最终的回退手段，处理标准流程可能遗漏的、或难以通过分块-召回范式发现的重复内容。
* **流程**: 将**未经分块的原始文档内容**整合到一个大型的Prompt中，直接请求LLM找出其中所有重复的片段及其位置。
* **挑战**: 此方法Token消耗巨大，且LLM输出的结果可能包含**内容幻觉**（生成了原文不存在的内容）。

### 3.5. 阶段 4: 溯源验证 (Provenance Verification)

* **目的**: 专门用于核查“直接LLM分析”步骤的输出，确保其结果的真实性，消除内容幻觉。
* **流程**:
  1. **精确匹配 (首选)**: 对LLM生成的每一对重复内容，尝试在原始文档中进行快速、零成本的**子字符串精确查找**。
  2. **模糊/语义匹配 (备选)**: 若精确匹配失败，则启动备用方案，计算LLM生成内容与原文各片段的**编辑距离**或**向量相似度**，在超过一个极高阈值（如0.95）时，才认为匹配成功，并**使用原文片段替换LLM生成的片段**。
* **处理**: 只有通过溯源验证的重复对才会被采纳，未通过的则被视为幻觉并丢弃。

## 4. 运行策略详解

### 4.1. 默认策略 (mode=default)

* **逻辑**:

  1. 执行`自适应分块`。
  2. 执行`ANN召回`，并将结果送入`Reranker精排`。
  3. **检查点1**: 评估精排后的候选对数量。若数量低于预设阈值，则认为初始召回不足，触发回退：
        * 执行`精准矩阵召回`，并将结果也送入`Reranker精排`。
  4. **合并候选对**: 将所有经过`Reranker精排`的候选对（来自ANN路径和可能的矩阵路径）合并去重。
  5. 将合并后的最终候选对列表送入`LLM验证与分析`。
  6. **检查点2**: 评估`LLM验证`后的最终结果数量。若数量低于预设阈值，则认为标准流程效果不佳，触发最终回退：
        * 将**原始文档**送入`直接LLM分析`，并对其输出进行`溯源验证`。
  7. **结果合并**: 将`LLM验证`和`溯源验证`两个路径产出的有效结果合并去重，作为最终输出。

### 4.2. 快速策略 (mode=fast)

* **逻辑**: 将**原始文档**直接送入`直接LLM分析`，然后进行`溯源验证`，最后输出结果。此策略追求极致的速度，但成本最高。

### 4.3. 稳健策略 (mode=robust)

* **逻辑**:
  1. **并行召回与精排**: 同时执行`ANN召回`和`精准矩阵召回`，将两路结果合并后，进行`Reranker精排`，再送入`LLM验证`。
  2. **并行直接分析**: 同时将**原始文档**送入`直接LLM分析`，并进行`溯源验证`。
  3. **最终合并**: 将上述两条并行路径产出的所有有效结果进行最终合并去重，作为最终输出。此策略追求最全面的结果，不计成本。

## 5. API接口设计

### 5.1. 端点 (Endpoint)

* **方法**: `POST`
* **路径**: `/api/v2/analyze`
* **查询参数 (Query Parameters)**:
  * `mode` (可选, 字符串): 用于指定运行策略。
    * `default` (默认值): 执行默认策略。
    * `fast`: 执行快速策略。
    * `robust`: 执行稳健策略。

### 5.2. 请求体 (Request Body)

* **Content-Type**: `application/json`
* **结构**:

    ```json
    {
      "config": {
        "OPENAI_API_KEY": "sk-...",
        "OPENAI_BASE_URL": "https://api.openai.com/v1",
        "CHAT_MODEL_NAME": "gpt-4-turbo",
        "EMBEDDING_MODEL_NAME": "text-embedding-3-large",
        "RERANK_MODEL_NAME": "bge-reranker-large"
      },
      "tuning_parameters": {
        "chunk_size": 512,
        "chunk_overlap": 128,
        "ann_top_k": 10,
        "matrix_similarity_threshold": 0.75,
        "rerank_threshold": 0.7,
        "rerank_min_candidates": 5,
        "llm_min_duplicates": 1
      },
      "documents": [
        {
          "documentId": 101,
          "page": 1,
          "content": "人工智能的发展正在深刻地改变着世界。"
        },
        {
          "documentId": 205,
          "content": "这个世界，正被人工智能的发展所深刻改变。"
        }
      ]
    }
    ```

* **字段说明**:
  * `config`: 包含模型端点和密钥等**外部依赖**的配置。
  * `tuning_parameters` (可选): 包含所有用于**微调算法行为**的参数和阈值。如果用户不提供此字段或其中的某个参数，系统将使用预设的默认值。
  * `documents`: 包含待查重的文档内容列表。

### 5.3. 响应体 (Response Body)

* **成功响应 (Status Code: 200 OK)**:
  * **结构**:

    ```json
    {
        "success": true,
        "message": "分析完成，在默认策略下发现 1 对重复内容。",
        "data": [
        {
            "documentId1": 101,
            "page1": 1,
            "content1": "人工智能的发展正在深刻地改变着世界。",
            "documentId2": 205,
            "page2": null,
            "content2": "这个世界，正被人工智能的发展所深刻改变。",
            "reason": "这两个片段虽然句式结构（主动与被动）和个别词语顺序不同，但其核心语义完全一致，都在描述“人工智能发展改变世界”这一事实，构成高度语义重复。",
            "score": 0.98
        }
        ],
        "total_count": 1,
        "processing_time": 8.62
    }
    ```

* **失败响应 (Status Code: 4xx/5xx)**:
  * **结构 (例如: 400 Bad Request)**:

    ```json
    {
        "success": false,
        "message": "输入验证失败: 'tuning_parameters.chunk_size' 必须大于 'chunk_overlap'。",
        "data": null,
        "total_count": 0,
        "processing_time": 0.01
    }
    ```

## 6. 主要数据结构 (Key Data Structures)

为了确保系统内部数据流的清晰和一致性，我们定义以下核心数据结构。

### 6.1. `DocumentInput` (API输入)

此结构直接映射自API请求体中的`documents`数组元素，是系统的原始输入。

```python
from typing import Optional
from pydantic import BaseModel, Field

class DocumentInput(BaseModel):
    documentId: int | str = Field(description="文档的唯一标识符")
    page: Optional[int] = Field(default=None, description="内容的页码，可选")
    content: str = Field(description="文本内容")
```

### 6.2. `TextSegment` (内部文本块)

这是系统内部处理的基本单元，由`自适应分块`步骤生成。它包含了文本内容、所有必要的元数据以及后续处理生成的向量。

```python
from typing import List, Optional
from dataclasses import dataclass, field

@dataclass
class TextSegment:
    id: str = field(description="文本块的全局唯一ID, e.g., 'doc_1_page_1_chunk_3'")
    documentId: int | str = field(description="所属文档的ID")
    page: Optional[int] = field(description="所属页码")
    chunk_id: int = field(description="在所属文档/页面内的块编号")
    content: str = field(description="文本块的实际内容")
    embedding: Optional[List[float]] = field(default=None, description="文本块的嵌入向量")
```

### 6.3. `DuplicateOutput` (最终输出项)

此结构用于封装一个经过所有流程最终确认的重复对，是API响应中data数组的元素。

```python
class DuplicateOutput(BaseModel):
    documentId1: int | str
    page1: Optional[int]
    content1: str
    documentId2: int | str
    page2: Optional[int]
    content2: str
    reason: str = Field(description="LLM给出的详细判断原因")
    score: float = Field(description="LLM给出的重复度分数 (0.0-1.0)")
```

### 6.4. `APIResponse` (最终API响应)

这是整个API请求的最终返回结构，包含了处理状态、结果、统计数据等。

```python
class APIResponse(BaseModel):
    success: bool
    message: str
    data: Optional[List[DuplicateOutput]]
    total_count: int = Field(default=0, description="发现的重复对总数")
    processing_time: float = Field(description="总处理时间（秒）")
```

## 7. 关键配置与阈值 (Key Configurations & Thresholds)

系统的行为和性能高度依赖于一系列可配置的参数和阈值。这些参数应作为系统配置项，允许在部署时或通过API请求动态调整。

* **分块配置 (Chunking Config)**
  * `chunk_size`: 固定大小分块策略中的块大小（字符数）。推荐值：512。
  * `chunk_overlap`: 固定大小分块策略中的重叠大小。推荐值：128。

* **召回配置 (Recall Config)**
  * `ann_top_k`: ANN召回时，为每个文本块检索的最相似邻居数量。推荐值：5-10。
  * `matrix_similarity_threshold`: 精准矩阵召回时，用于筛选候选对的余弦相似度阈值。推荐值：0.75。

* **精排配置 (Rerank Config)**
  * `rerank_threshold`: Reranker模型输出的置信度分数阈值，低于此值的候选对将被过滤。推荐值：0.7（具体值需根据所选Reranker模型进行校准）。

* **回退触发器 (Fallback Triggers)**
  * `rerank_min_candidates`: 在`默认策略`中，若Reranker精排后的候选对数量低于此值，则触发`精准矩阵召回`。推荐值：5。
  * `llm_min_duplicates`: 在`默认策略`中，若LLM验证后的最终结果数量低于此值，则触发`直接LLM分析`。推荐值：1。

* **重试与超时配置 (Retry & Timeout Config)**
  * `max_retries`: 外部API调用的最大重试次数。推荐值：3。
  * `retry_delay`: 重试间隔时间（秒）。推荐值：1。
  * `api_timeout`: 单次API调用的超时时间（秒）。推荐值：30。
  * `llm_timeout`: LLM调用的超时时间（秒）。推荐值：60。

* **参数验证规则 (Parameter Validation Rules)**
  * `chunk_size` > `chunk_overlap`
  * `rerank_threshold` ∈ [0, 1]
  * `matrix_similarity_threshold` ∈ [0, 1]
  * `ann_top_k` > 0

## 8. 错误处理与日志记录

### 8.1. 错误处理

* **输入验证**: API层应对请求体进行严格验证。对于无效输入（如缺少字段、类型错误、参数范围错误），应返回`400 Bad Request`状态码及详细错误信息。
* **外部服务依赖**: 对所有外部API调用（如LLM、向量数据库）都应设置合理的超时时间，并捕获可能发生的连接错误、认证失败等异常。
  * **重试机制**: 对于临时性错误（如网络超时、服务暂时不可用），实施指数退避重试策略。
  * **降级策略**: 当LLM服务长时间不可用时，系统应能够降级到仅使用向量相似度和Reranker的结果，并在响应中明确标注降级状态。
  * **熔断器模式**: 实施熔断器模式，在外部服务错误率过高时暂时停止调用，避免级联故障。
* **任务执行**: 任何在处理管道中发生的预期外错误都应被捕获，并返回`500 Internal Server Error`。
* **资源保护**: 实施请求限流和资源使用监控，防止单个请求消耗过多系统资源。

### 8.2. 日志记录

为了便于调试、监控和性能分析，系统应在关键节点记录详细的结构化日志。每个API请求都应分配一个唯一的`request_id`，并贯穿其整个生命周期。

* **请求入口**: 记录请求来源、模式、文档数量等。
* **分块阶段**: 记录采用的分块策略（语义或固定）及生成的分块总数。
* **召回阶段**: 记录各召回路径（ANN/矩阵）生成的候选对数量。
* **精排阶段**: 记录精排前后的候选对数量及过滤率。
* **LLM阶段**: 记录送入LLM验证的对数、Token消耗、以及最终确认的重复对数。
* **回退触发**: 当任何回退策略被触发时，应记录明确的日志信息，说明触发原因和条件。
* **请求出口**: 记录总处理时间、最终发现的重复对总数以及响应状态。

## 9. 性能监控与指标

### 9.1. 关键性能指标 (KPIs)

* **处理性能指标**:
  * `requests_per_second`: 每秒处理的请求数
  * `average_processing_time`: 平均处理时间
  * `p95_processing_time`: 95分位数处理时间
  * `throughput_tokens_per_second`: Token处理吞吐量

* **质量指标**:
  * `recall_rate`: 召回率（通过人工标注数据集验证）
  * `precision_rate`: 精确率
  * `false_positive_rate`: 误报率
  * `false_negative_rate`: 漏报率

* **系统健康指标**:
  * `error_rate`: 错误率
  * `external_api_success_rate`: 外部API调用成功率
  * `fallback_trigger_rate`: 回退策略触发率
  * `resource_utilization`: 资源利用率（CPU、内存、GPU）

### 9.2. 监控实施

* **实时监控**: 使用Prometheus + Grafana构建实时监控仪表板
* **告警机制**: 当关键指标超出阈值时自动发送告警
* **性能基线**: 建立性能基线，定期评估系统性能变化趋势

## 10. 安全与隐私

### 10.1. 数据安全

* **API密钥管理**: 使用环境变量或专门的密钥管理服务（如HashiCorp Vault）存储敏感信息
* **数据加密**: 对传输中和静态存储的敏感数据进行加密
* **访问控制**: 实施基于角色的访问控制（RBAC）和API限流

### 10.2. 隐私保护

* **数据最小化**: 仅处理完成任务所必需的最小数据集
* **数据留存策略**: 明确定义数据留存时间，定期清理过期数据
* **匿名化处理**: 在可能的情况下对敏感信息进行匿名化处理
* **合规性**: 确保符合相关数据保护法规（如GDPR、CCPA）

## 11. 部署与可扩展性

* **容器化**: 整个服务应被打包成一个Docker镜像，以实现环境一致性和快速部署。
* **水平扩展**: 核心API服务应设计为**无状态 (Stateless)**，不保存任何会话信息。这使得可以通过简单地增加服务实例数量（例如在Kubernetes中使用ReplicaSet）来水平扩展，以应对高并发请求。
* **异步处理**: 对于可能耗时较长的查重任务（特别是`稳健策略`），可以引入异步处理机制。API可以立即返回一个`task_id`，客户端通过一个单独的`/status/{task_id}`端点来轮询任务状态和获取最终结果。这需要一个任务队列（如Celery + Redis/RabbitMQ）作为支撑。
* **依赖服务**:
  * **向量数据库**: 在生产环境中，应使用独立的、可扩展的向量数据库服务（如Milvus, Weaviate, Pinecone或云厂商提供的服务），而不是内存中的ChromaDB。
  * **模型服务**: 对于自托管的嵌入或Reranker模型，应使用专门的模型服务框架（如NVIDIA Triton Inference Server, vLLM）进行部署，以获得最佳的推理性能和资源利用率。

## 12. 未来工作与展望

* **自适应阈值**: 研究并开发一种机制，能够根据输入数据的统计特性（如文本长度、领域复杂度）动态调整召回和精排的阈值，进一步提升智能化水平。
* **多模态支持**: 将当前架构扩展，以支持对文档中的图片、表格、公式等非文本内容进行查重。
* **用户反馈闭环**: 设计一个API端点，允许用户对查重结果进行反馈（如标记“误报”或“漏报”）。这些反馈数据可用于持续微调Reranker模型和LLM的Prompt，形成一个自我优化的闭环系统。
* **知识图谱应用**: 对于特定领域的、结构化程度高的文档（如法律合同、技术规范），可以探索构建知识图谱，从实体和关系层面进行更深层次的逻辑和事实查重。
* **格式化支持**: 将格式混乱的文本，根据语义重新构建逻辑清晰的章节段落，并以此引入更高性能的基于规则的查重、基于章节权重的查重等。
