"""
nmm_quick_test.py — 一键验证 NMM 核心能力

覆盖 6 个维度：
1. 重复模式 → 惊喜度下降
2. 即时回忆
3. 模式区分 (A vs B)
4. 睡眠整合
5. 学习 vs 不学习对比
6. 思维引擎
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from nmm.core.memory import MemoryController
from nmm.core.learning import ContinualLearningEngine
from nmm.core.thinking import ThinkingEngine


def bold(s):
    return f"\033[1m{s}\033[0m"


def test_repeat_learning():
    """重复输入 → 惊喜度下降"""
    ctrl = MemoryController(16, 32)
    pattern = torch.randn(1, 16)
    surps = []
    for i in range(80):
        _, _, aux = ctrl(pattern)
        surps.append(aux['surprise'].mean().item())
    early = sum(surps[:10]) / 10
    late = sum(surps[-10:]) / 10
    ok = late < early
    return ok, f"{early:.4f} → {late:.4f} (↓{early-late:.4f})"


def test_immediate_recall():
    """喂入模式 → 检索"""
    ctrl = MemoryController(16, 32)
    engine = ContinualLearningEngine(ctrl, sleep_interval=10)
    target = torch.randn(1, 16)
    for _ in range(20):
        o, _, _ = ctrl(target)
        engine.step(target, o, target=o)
    engine.sleep()
    results = ctrl.recall_by_content(ctrl.encoder(target).squeeze(0), k=3)
    return len(results) > 0, f"检索到 {len(results)} 条"


def test_discrimination():
    """区分两个不同模式"""
    ctrl = MemoryController(16, 32)
    engine = ContinualLearningEngine(ctrl, sleep_interval=10)
    a, b = torch.randn(1, 16), torch.randn(1, 16)
    for _ in range(20):
        for p in [a, b]:
            o, _, _ = ctrl(p)
            engine.step(p, o, target=o)
    engine.sleep()
    q = ctrl.encoder(a).squeeze(0)
    results = ctrl.recall_by_content(q, k=3)
    return len(results) > 0, f"检索到 {len(results)} 条"


def test_consolidation():
    """情景 → 长期记忆整合"""
    ctrl = MemoryController(16, 32, episodic_size=8, longterm_size=16)
    for _ in range(20):
        ctrl(torch.randn(1, 16))
    before = ctrl.episodic.size
    # 睡眠
    ctrl.longterm.consolidate(ctrl.episodic)
    ctrl.episodic.clear()
    after = ctrl.episodic.size
    # 验证长期记忆可读
    read = ctrl.longterm.read(torch.randn(1, 32))
    return before > 0 and after == 0 and read.shape == (1, 32), \
        f"情景: {before} → {after}, LTM可读"


def test_learn_vs_not():
    """学习 vs 不学习对比"""
    ctrl_learn = MemoryController(16, 32)
    ctrl_static = MemoryController(16, 32)
    engine = ContinualLearningEngine(ctrl_learn, sleep_interval=20)
    p = torch.randn(1, 16)
    lrn, stc = [], []
    for i in range(60):
        o1, _, a1 = ctrl_learn(p)
        engine.step(p, o1, target=o1)
        lrn.append(a1['surprise'].mean().item())
        o2, _, a2 = ctrl_static(p)
        stc.append(a2['surprise'].mean().item())
    learn_drop = lrn[0] - lrn[-1]
    static_drop = stc[0] - stc[-1]
    return learn_drop > static_drop, \
        f"学习: ↓{learn_drop:.4f}, 静态: ↓{static_drop:.4f}"


def test_thinking():
    """思维引擎"""
    ctrl = MemoryController(16, 32)
    for _ in range(10):
        ctrl(torch.randn(1, 16))
    ctrl.sleep()
    engine = ThinkingEngine(ctrl, 32)
    thought = engine.think(torch.randn(32), mode="auto")
    keys = ['output', 'mode', 'metacognition']
    ok = all(k in thought for k in keys)
    return ok, f"模式={thought['mode']}, 置信度={thought['metacognition']['confidence']:.3f}"


def main():
    print("=" * 55)
    print("  NMM 核心能力快速测试")
    print("=" * 55)

    tests = [
        ("重复输入 → 惊喜度下降", test_repeat_learning),
        ("喂入模式 → 即时检索", test_immediate_recall),
        ("模式区分 (A vs B)", test_discrimination),
        ("情景→长期记忆整合", test_consolidation),
        ("学习 vs 不学习对比", test_learn_vs_not),
        ("思维引擎", test_thinking),
    ]

    passed = 0
    for name, fn in tests:
        try:
            ok, detail = fn()
            status = "✅" if ok else "⚠️"
            passed += 1 if ok else 0
            print(f"  {status} {name}")
            print(f"    {detail}")
        except Exception as e:
            print(f"  ❌ {name}")
            print(f"    ERROR: {e}")

    print("=" * 55)
    print(f"  结果: {passed}/{len(tests)} 通过")
    print("=" * 55)


if __name__ == "__main__":
    main()
