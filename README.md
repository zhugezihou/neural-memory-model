# Neural Memory Model (NMM)

**以记忆为中心的神经网络架构** — 让 AI 像人一样持续学习、成长、思考、创造。

## 核心目标

让 AI 像人一样通过持续使用不断成长：

| 认知能力 | 人类对应 | NMM 实现 |
|---------|---------|---------|
| **记忆** | 海马体 + 新皮层 | 双层记忆（情景缓冲 + 长期记忆） |
| **遗忘** | 遗忘曲线（Ebbinghaus） | 权重衰减 + LRU 淘汰 + 巩固保护 |
| **惊喜** | 多巴胺预测误差 | 可学习预测器 → 梯度驱动的 surprise 门控 |
| **思考** | 默认模式网络 (DMN) | 关联 → 推理 → 创造引擎 |
| **元认知** | 前额叶皮层 | 知识边界感知 + 置信度评估 |
| **持续学习** | 突触可塑性 + 睡眠巩固 | Online SGD + 海马体重放 + EWC |
| **冲突记忆** | 认知失调 | 上下文切换 + 置信度仲裁 |

## 架构

```
Input
  │
  ├→ Encoder → [Episodic Buffer (海马体)]
  │                │ 快速写入，循环队列
  │                │ 写入条件：surprise > 阈值
  │                │
  ├→ Surprise Module ← 预测器（可在线优化）
  │    预测误差大 = 惊喜 → 写入情景
  │    预测误差小 = 熟悉 → 不用存
  │                │
  │                ▼ (睡眠期)
  │         [LongTerm Memory (新皮层)]
  │           内容寻址 + 概念聚类
  │           关联图 + 巩固计数器
  │                │
  └────────────────┼────────────────→ Output
                   │
             [Thinking Engine]
             联想 → 推理 → 创造
                   │
             [MetaCognition]
             我知道什么 / 我不知道什么
```

## 代码结构

```
nmm/
├── __init__.py
├── core/
│   ├── __init__.py
│   ├── memory.py      # Phase 1+2: 记忆系统
│   │   ├── ContentAddressableMemory     — 可寻址外部记忆矩阵
│   │   ├── SurpriseModule               — 惊喜度计算（可学习预测器）
│   │   ├── ForgettingMechanism          — 遗忘曲线（使用率+年龄保护）
│   │   ├── EpisodicBuffer               — 情景缓冲（循环队列）
│   │   ├── LongTermMemory               — 长期记忆（概念+关联+巩固）
│   │   ├── ConflictMemoryManager        — 冲突记忆共存管理
│   │   └── MemoryController             — 整合控制器
│   │
│   ├── thinking.py    # Phase 3: 思维引擎
│   │   ├── AssociationEngine  — 直接/传递/类比关联
│   │   ├── ReasoningEngine    — 传递/时间/因果/归纳推理
│   │   ├── CreativeEngine     — 重组/变异/抽象/反事实
│   │   ├── MetaCognition      — 知识边界/置信度/盲区检测
│   │   └── ThinkingEngine     — 整合思维循环
│   │
│   └── learning.py    # Phase 4: 持续学习
│       ├── OnlineLearner         — 每次交互后在线更新
│       ├── SleepConsolidator     — 空闲期深度整合
│       ├── ForgettingDefense     — EWC + 重放 + 保护
│       └── ContinualLearningEngine — 整合学习循环
│
└── tests/
    └── test_comprehensive.py  — 12 项端到端测试
```

## 使用方法

```python
from nmm.core.memory import MemoryController

# 创建记忆系统
controller = MemoryController(
    input_dim=64,
    hidden_dim=128,
    episodic_size=256,   # 情景缓冲容量
    longterm_size=512,   # 长期记忆槽数
    concept_count=32,    # 概念数量
)

# 每步处理
for input_vector in data_stream:
    output, state, aux = controller(input_vector)

# 睡眠巩固
controller.sleep()

# 联想检索
results = controller.recall_by_content(query_vector, k=5)
```

**持续学习模式**：

```python
from nmm.core.memory import MemoryController
from nmm.core.learning import ContinualLearningEngine

controller = MemoryController(64, 128, episodic_size=32, longterm_size=64)
engine = ContinualLearningEngine(controller, sleep_interval=50)

for x in data_stream:
    output, state, aux = controller(x)
    stats = engine.step(x, output, target=output)  # 自动学习

# 查看成长报告
report = engine.get_growth_report()
print(f"已学习 {report['total_steps']} 步, 睡眠 {report['sleep_cycles']} 次")
```

**思维模式**：

```python
from nmm.core.thinking import ThinkingEngine

engine = ThinkingEngine(controller, hidden_dim=128)

# 自动选择模式（associate/reason/create）
thought = engine.think(query, mode="auto")
print(f"使用模式: {thought['mode']}")
print(f"元认知: 置信度={thought['metacognition']['confidence']:.3f}")
```

## 学习机制详解

### 1. 在线学习（Online Learning）
每次交互后立即优化预测器，使系统更快识别熟悉的模式。

### 2. 睡眠整合（Sleep Consolidation）
- **海马体重放**：从长期记忆中采样重放，巩固高误差记忆
- **概念更新**：聚类中心随整合数据微调
- **关联图构建**：相似记忆间建立连接

### 3. 遗忘防御（Forgetting Defense）
- **EWC 保护**：重要参数受弹性权重约束
- **记忆重放**：旧记忆定期重放防止覆盖
- **巩固计数器**：反复访问的记忆越来越难被遗忘

## 成长路径

| 阶段 | 表现 | 机制 |
|------|------|------|
| **第1天** | 惊喜度高，什么都想记住 | 大量写入情景缓冲 |
| **第1周** | 识别常见模式，惊喜度下降 | 预测器优化 + 概念形成 |
| **第1月** | 知识结构化，能联想推理 | 长期记忆关联图成熟 |
| **持续** | 越来越高效，能类比创造 | 学习系统稳定运行 |

## 理论基础

| 论文 | 贡献 | 融合到 NMM |
|------|------|-----------|
| **Titans** (Google 2024) | 惊喜度驱动的神经长期记忆 | SurpriseModule + 测试时学习 |
| **DNC** (DeepMind 2016) | 可微分外部记忆 + 读写头 | ContentAddressableMemory |
| **NTM** (DeepMind 2014) | 首个可微分外部记忆 | 记忆矩阵设计 |
| **Nested Learning** (Google 2025) | 多级优化防遗忘 | EWC + 重放防御 |
| **Larimar** (2024) | 海马体-新皮层交互 | 双层记忆架构 |
| **Atkinson-Shiffrin** (1968) | 人类记忆模型 | 情景→长期记忆流程 |

## 运行测试

```bash
cd neural-memory-model
python3 -m nmm.tests.test_comprehensive
```
