# Neural Memory Model — 调研资料汇总

## 核心论文

### Titans: Learning to Memorize at Test Time
- **作者**: Behrouz, Shi, et al. (Google Research)
- **时间**: 2024.12
- **链接**: https://arxiv.org/abs/2501.00663
- **核心贡献**:
  - 神经长期记忆模块（MLP 作为记忆，在测试时持续更新权重）
  - 惊喜度(Surprise)指标：梯度大小衡量信息新颖性
  - 三种集成方式：MAC (Memory as Context)、MAG (Memory as Gating)、MAL (Memory as Layer)
  - 支持 2M+ token 上下文窗口
  - 170M-760M 参数模型在 BABILong 上超越 GPT-4

### Differentiable Neural Computer (DNC)
- **作者**: Graves et al. (DeepMind)
- **时间**: 2016
- **链接**: https://nature.com/articles/nature20101
- **核心贡献**:
  - 外部记忆矩阵 + 可微分读写头
  - 基于内容的寻址 + 动态内存分配
  - 图解 London Underground、族谱推理

### Memory-Augmented Neural Networks (MANN)
- **作者**: Santoro et al. (DeepMind)
- **时间**: 2016
- **链接**: https://proceedings.mlr.press/v48/santoro16.html
- **核心贡献**:
  - 元学习 + 外部记忆实现少样本学习
  - 绑定( Binding )机制：key-value 记忆存储
  - LSTM controller + 外部 memory matrix

### Nested Learning (Google Research, NeurIPS 2025)
- **链接**: https://research.google/blog/introducing-nested-learning/
- **核心贡献**:
  - 多级嵌套优化：架构和优化算法是同一概念的不同层级
  - 解决灾难性遗忘的新范式

### Larimar: Memory-Augmented LLM
- **时间**: 2024
- **核心贡献**:
  - 海马体-新皮层交互：episodic memory（快速写入）+ semantic memory（LLM 权重）
  - LLM decoder 根据 episodic memory 内容调整输出

## 认知科学基础

### Atkinson-Shiffrin 记忆模型 (1968)
- 感觉记忆 → 工作记忆 → 长期记忆
- 复述(Rehearsal) 是从工作记忆到长期记忆的关键

### 海马体与新皮层
- 海马体：快速编码情景记忆，模式分离(Pattern Separation)
- 新皮层：慢速整合为语义记忆，模式完成(Pattern Completion)
- 睡眠期记忆巩固：海马体回放到新皮层

### Surprise 与记忆
- 人类对意外事件的记忆更深刻和持久
- 多巴胺能神经元编码预测误差（惊喜度）
- Titans 将其实现为损失函数的梯度

## 版权注意

1. **论文本身**：arXiv 论文通常允许自由分发和引用
2. **代码实现**：引用时不得复制受版权保护的源代码
3. **数学公式**：可以独立实现论文中的算法
4. **数据集**：注意各数据集的许可协议
5. **参考实现**：
   - Titans 官方实现尚未完全开源（部分代码在 Google Research 仓库）
   - DNC 有 DeepMind 的开源实现（Apache 2.0）
   - 本项目为独立实现，不复制上述代码
