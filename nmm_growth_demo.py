"""
nmm_growth_demo.py — 成长模拟演示

展示一个"新生的"NMM系统在3000步交互中的成长过程。
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from nmm.core.memory import MemoryController
from nmm.core.learning import ContinualLearningEngine


def main():
    print("=" * 60)
    print("  NMM 成长模拟")
    print("  模拟一个模型从'生疏'到'熟练'的 3000 步过程")
    print("=" * 60)

    dim = 16
    ctrl = MemoryController(dim, dim * 2,
                             episodic_size=32, longterm_size=128,
                             concept_count=16)
    engine = ContinualLearningEngine(ctrl, sleep_interval=100, learning_rate=0.005)

    # 生成测试模式：3个固定模式 + 随机噪声
    patterns = {
        "alpha": torch.randn(1, dim),
        "beta": torch.randn(1, dim),
        "gamma": torch.randn(1, dim),
    }

    # 每 N 步记录一次
    milestones = [0, 100, 300, 500, 1000, 2000, 3000]
    records = []
    log_interval = 50

    for step in range(1, 3001):
        # 前80%用固定模式，后20%用随机（模拟真实场景中新旧知识混合）
        if step < 2000:
            pattern = patterns[["alpha", "beta", "gamma"][step % 3]]
        else:
            if torch.rand(1).item() < 0.7:
                pattern = patterns[["alpha", "beta", "gamma"][step % 3]]
            else:
                pattern = torch.randn(1, dim)  # 新模式

        output, state, aux = ctrl(pattern)
        engine.step(pattern, output, target=output)

        if step in milestones or step % log_interval == 0:
            records.append({
                "step": step,
                "surprise": aux['surprise'].mean().item(),
                "episodic": ctrl.episodic.size,
                "longterm_writes": ctrl.total_writes.item(),
                "sleeps": engine._sleeps,
            })

    # 输出结果
    print(f"\n{'步数':>6} | {'惊喜度':>8} | {'情景':>4} | {'写入':>6} | {'睡眠':>4}")
    print("-" * 45)
    for r in records:
        print(f"{r['step']:>6} | {r['surprise']:.4f} | {r['episodic']:>4} | "
              f"{r['longterm_writes']:>6} | {r['sleeps']:>4}")

    print("\n--- 成长总结 ---")
    first = records[0]
    last = records[-1]
    print(f"总步数: {last['step']}")
    print(f"睡眠周期: {last['sleeps']}")
    print(f"惊喜度: {first['surprise']:.4f} → {last['surprise']:.4f}")
    print(f"长期记忆写入: {last['longterm_writes']}")
    print(f"情景缓冲: {last['episodic']}/{ctrl.episodic.max_size}")

    # 最终检索测试
    print("\n--- 检索验证 ---")
    for name, pat in patterns.items():
        encoded = ctrl.encoder(pat).squeeze(0)
        results = ctrl.recall_by_content(encoded, k=2)
        print(f"[{name}] 检索到 {len(results)} 条 (最高分={results[0]['score']:.3f})")

    # 元认知
    print("\n--- 元认知 ---")
    from nmm.core.thinking import MetaCognition
    meta = MetaCognition()
    for name, pat in patterns.items():
        encoded = ctrl.encoder(pat).squeeze(0)
        knowledge = meta.assess_knowledge(ctrl, encoded)
        print(f"[{name}] 有知识={knowledge['has_knowledge']}, 置信度={knowledge['confidence']:.3f}")

    print("\n" + "=" * 60)
    print(f"  成长模拟完成 — 3000 步中的学习轨迹已记录")
    print("=" * 60)


if __name__ == "__main__":
    main()
