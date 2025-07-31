# Prism 文档查重服务目录结构

本项目采用模块化设计，各模块之间松耦合，便于维护和扩展。

## 目录结构概览

```bash
Prism/
├── src/                           # 源代码目录
│   ├── api/                       # API 层
│   │   └── v2/                    # API v2 版本
│   ├── core/                      # 核心处理管道
│   │   ├── chunking/              # 文档分块模块
│   │   ├── retrieval/             # 候选对检索模块
│   │   ├── reranking/             # 重排序模块
│   │   ├── llm/                   # LLM 验证模块
│   │   └── verification/          # 溯源验证模块
│   ├── orchestration/             # 编排与策略层
│   │   └── strategies/            # 具体策略实现
│   ├── models/                    # 数据模型定义
│   ├── utils/                     # 通用工具函数
│   ├── config/                    # 配置管理
│   ├── monitoring/                # 监控与指标
│   └── security/                  # 安全相关功能
├── tests/                         # 测试目录
│   ├── unit/                      # 单元测试
│   ├── integration/               # 集成测试
│   └── performance/               # 性能测试
├── docs/                          # 文档目录
│   └── api/                       # API 文档
├── deployment/                    # 部署相关
│   ├── docker/                    # Docker 配置
│   └── kubernetes/                # Kubernetes 配置
├── scripts/                       # 脚本文件
├── prism_api_architecture.md      # 架构设计文档
└── directory_structure.md         # 本文件
```

## 模块详细说明

### src/api/ - API 层

负责处理HTTP请求，参数验证，响应格式化等。

- **v2/**: API v2版本实现

  - 路由定义
  - 请求/响应处理
  - 输入验证
  - 错误处理

### src/core/ - 核心处理管道

包含文档查重的核心算法和处理逻辑。

#### src/core/chunking/ - 文档分块模块

- 语义分块实现
- 固定大小重叠分块
- 分块质量检查
- 元数据处理

#### src/core/retrieval/ - 候选对检索模块

- ANN (近似最近邻) 召回
- 精准矩阵召回
- 向量化处理
- 相似度计算

#### src/core/reranking/ - 重排序模块

- Cross-Encoder 重排序
- 候选对过滤
- 分数标准化

#### src/core/llm/ - LLM 验证模块

- LLM 调用封装
- Prompt 模板管理
- 结果解析
- 重试机制

#### src/core/verification/ - 溯源验证模块

- 精确匹配验证
- 模糊/语义匹配
- 幻觉检测
- 结果纠正

### src/orchestration/ - 编排与策略层

负责协调各个处理步骤，实现不同的执行策略。

#### src/orchestration/strategies/ - 策略实现

- 默认策略 (default)
- 快速策略 (fast)
- 稳健策略 (robust)
- 策略工厂模式

### src/models/ - 数据模型

定义系统中使用的所有数据结构。

- DocumentInput
- TextSegment
- DuplicateOutput
- APIResponse
- 配置模型

### src/utils/ - 通用工具

提供各模块共用的工具函数。

- 文本处理工具
- 数学计算工具
- 时间处理工具
- 文件操作工具

### src/config/ - 配置管理

统一管理系统配置和参数。

- 默认配置
- 环境变量处理
- 配置验证
- 动态配置更新

### src/monitoring/ - 监控与指标

实现性能监控和指标收集。

- 性能指标收集
- 日志管理
- 健康检查
- 告警机制

### src/security/ - 安全功能

处理安全相关功能。

- API 密钥管理
- 访问控制
- 数据加密
- 隐私保护

## 设计原则

### 1. 模块化

每个模块都有明确的职责边界，可以独立开发、测试和维护。

### 2. 解耦合

模块间通过定义良好的接口进行交互，减少直接依赖。

### 3. 可扩展性

新的分块策略、检索方法或验证算法可以easily添加到相应模块中。

### 4. 可测试性

每个模块都可以独立进行单元测试，同时支持集成测试。

### 5. 配置驱动

通过配置文件和环境变量控制系统行为，无需修改代码。

## 模块间依赖关系

``` bash
API Layer
    ↓
Orchestration Layer
    ↓
Core Processing Modules
    ↓
Utils & Models
```

- API 层依赖编排层
- 编排层协调核心处理模块
- 核心模块使用通用工具和数据模型
- 监控和安全模块为横切关注点，可被其他模块调用

这种设计确保了系统的可维护性、可扩展性和可测试性。
