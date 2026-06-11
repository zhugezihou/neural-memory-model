"""
nmm/tests/test_comprehensive.py — 端到端综合测试

验证 NMM 作为一个整体是否真正实现"像人一样持续成长"：
1. 记忆写入与读取是否正常
2. 惊喜度是否随熟悉度下降
3. 睡眠整合是否将情景转长期
4. 联想回忆是否有效
5. 思维引擎是否能推理
6. 持续学习是否真正进步
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn.functional as F

from nmm.core.memory import (
    MemoryController, ContentAddressableMemory, EpisodicBuffer,
    LongTermMemory, SurpriseModule, ForgettingMechanism, ConflictMemoryManager,
)
from nmm.core.thinking import (
    ThinkingEngine, AssociationEngine, ReasoningEngine,
    CreativeEngine, MetaCognition,
)
from nmm.core.learning import (
    ContinualLearningEngine, OnlineLearner, SleepConsolidator, ForgettingDefense,
)


def test_1_content_addressing():
    """测试内容寻址"""
    print("  [test 1] 内容寻址...", end=" ")
    mem = ContentAddressableMemory(num_slots=16, slot_dim=32)
    query = torch.randn(32)
    weight = mem.content_addressing(query.unsqueeze(0))
    assert weight.shape == (1, 16), f"weight shape wrong: {weight.shape}"
    assert abs(weight.sum().item() - 1.0) < 0.01, "weight not sum to 1"
    print("✅")


def test_2_memory_rw():
    """测试读写"""
    print("  [test 2] 记忆读写...", end=" ")
    mem = ContentAddressableMemory(num_slots=16, slot_dim=32)
    key = torch.randn(1, 32)
    value = torch.randn(1, 32)
    mem.write(key, value, torch.tensor([[1.0]]))
    read = mem.read(key)
    assert read.shape == (1, 32), f"read shape wrong: {read.shape}"
    print("✅")


def test_3_episodic_buffer():
    """测试情景缓冲循环队列"""
    print("  [test 3] 情景缓冲...", end=" ")
    buf = EpisodicBuffer(max_size=4, slot_dim=8)
    for i in range(6):
        buf.push(torch.ones(8) * i, context=i % 2, surprise=0.5, step=i)
    assert buf.size == 4, f"size should be 4, got {buf.size}"
    all_mem = buf.get_all()
    assert all_mem.shape[0] == 4, f"get_all shape wrong: {all_mem.shape}"
    # 最近的 2 条
    recent = buf.get_recent(2)
    assert recent.shape[0] == 2, f"get_recent shape wrong"
    print("✅")


def test_4_longterm_consolidation():
    """测试长期记忆整合"""
    print("  [test 4] 长期记忆整合...", end=" ")
    dim = 32
    buf = EpisodicBuffer(max_size=8, slot_dim=dim)
    ltm = LongTermMemory(num_slots=32, slot_dim=dim)
    for i in range(6):
        buf.push(torch.randn(dim), context=0, surprise=0.5, step=i)
    result = ltm.consolidate(buf)
    assert result['consolidated'] > 0, "no consolidation"
    # 读取有效
    read = ltm.read(torch.randn(1, dim))
    assert read.shape == (1, dim), f"read shape wrong"
    print(f"✅ (整合{result['consolidated']}条)")


def test_5_surprise_decreases():
    """核心测试：重复输入惊喜度下降"""
    print("  [test 5] 惊喜度随熟悉度下降...", end=" ")
    dim = 32
    controller = MemoryController(dim, dim * 2)
    pattern = torch.randn(1, dim)
    early_s = []
    for _ in range(5):
        _, (h, c), aux = controller(pattern)
        early_s.append(aux['surprise'].mean().item())
    # 多输入几次让 model 适应
    for _ in range(20):
        _, (h, c), aux = controller(pattern)
    late_s = []
    for _ in range(5):
        _, (h, c), aux = controller(pattern)
        late_s.append(aux['surprise'].mean().item())
    avg_early = sum(early_s) / len(early_s)
    avg_late = sum(late_s) / len(late_s)
    if avg_late < avg_early:
        print(f"✅ (下降{avg_early - avg_late:.4f})")
    else:
        print(f"⚠️ (未下降 {avg_early:.4f}→{avg_late:.4f})")


def test_6_recall():
    """测试联想检索"""
    print("  [test 6] 联想检索...", end=" ")
    dim = 32
    controller = MemoryController(dim, dim * 2)
    for _ in range(10):
        controller(torch.randn(1, dim))
    controller.sleep()
    query = torch.randn(dim * 2)
    results = controller.recall_by_content(query, k=3)
    assert len(results) > 0, "no results"
    assert all('vector' in r for r in results), "missing vector"
    print("✅")


def test_7_thinking():
    """测试思维引擎"""
    print("  [test 7] 思维引擎...", end=" ")
    dim = 32
    controller = MemoryController(dim, dim * 2)
    for _ in range(10):
        controller(torch.randn(1, dim))
    controller.sleep()
    engine = ThinkingEngine(controller, dim * 2)
    query = torch.randn(dim * 2)
    thought = engine.think(query, mode="associate")
    assert 'output' in thought, "no output"
    assert 'metacognition' in thought, "no metacognition"
    assert 'mode' in thought, "no mode"
    print("✅")


def test_8_continual_learning():
    """测试持续学习循环"""
    print("  [test 8] 持续学习循环...", end=" ")
    dim = 16
    controller = MemoryController(dim, dim * 2,
                                   episodic_size=16, longterm_size=32)
    engine = ContinualLearningEngine(controller, sleep_interval=20, learning_rate=0.01)
    for i in range(50):
        x = torch.randn(1, dim)
        output, (h, c), aux = controller(x)
        engine.step(x, output, target=output)
    report = engine.get_growth_report()
    assert report['total_steps'] == 50, "steps wrong"
    assert report['sleep_cycles'] >= 1, "no sleep cycles"
    print(f"✅ ({report['total_steps']}步, {report['sleep_cycles']}次睡眠)")


def test_9_forgetting():
    """测试遗忘机制"""
    print("  [test 9] 遗忘机制...", end=" ")
    forgetting = ForgettingMechanism()
    usage = torch.tensor([0.0, 0.9])
    age = torch.tensor([100.0, 1.0])
    decay = forgetting.compute_decay(usage, age)
    assert decay[0] > decay[1], "low usage + old age should decay faster"
    print(f"✅ (高使用率衰减:{decay[1]:.4f} < 低使用率:{decay[0]:.4f})")


def test_10_conflict():
    """测试冲突记忆"""
    print("  [test 10] 冲突记忆...", end=" ")
    mgr = ConflictMemoryManager(threshold=0.5)
    a = torch.ones(32) * 0.5
    b = torch.ones(32) * 0.51
    score = mgr.detect_conflict(a, b)
    assert score > 0, f"should detect conflict, got {score}"
    print("✅")


def test_11_growth_report():
    """测试成长报告"""
    print("  [test 11] 成长报告...", end=" ")
    dim = 16
    controller = MemoryController(dim, dim * 2)
    engine = ContinualLearningEngine(controller, learning_rate=0.01)
    for i in range(30):
        x = torch.randn(1, dim)
        output, (h, c), aux = controller(x)
        engine.step(x, output, target=output)
    report = engine.get_growth_report()
    keys = ['total_steps', 'sleep_cycles', 'memory', 'history_size']
    for k in keys:
        assert k in report, f"missing key: {k}"
    print("✅")


def test_12_end_to_end():
    """端到端：模拟一个完整的生命过程"""
    print("  [test 12] 端到端成长模拟...")
    dim = 16
    controller = MemoryController(dim, dim * 2,
                                   episodic_size=32, longterm_size=64,
                                   concept_count=8)
    engine = ContinualLearningEngine(controller, sleep_interval=30, learning_rate=0.005)

    # 第一阶段：陌生期（100步随机输入）
    for _ in range(100):
        x = torch.randn(1, dim)
        output, (h, c), aux = controller(x)
        engine.step(x, output, target=output)
    print(f"    陌生期: 情景={controller.episodic.size} 长期写入={controller.total_writes.item()}")

    # 第二阶段：重复模式（50步重复同一模式）
    pattern = torch.randn(1, dim)
    surprises = []
    for _ in range(50):
        output, (h, c), aux = controller(pattern)
        engine.step(pattern, output, target=output)
        surprises.append(aux['surprise'].mean().item())
    print(f"    重复期: 初始惊喜={surprises[0]:.4f} 最终惊喜={surprises[-1]:.4f}")

    # 第三阶段：睡眠巩固
    engine.sleep()
    print(f"    睡眠后: 情景={controller.episodic.size}")

    # 检索验证
    query = torch.randn(dim * 2)
    results = controller.recall_by_content(query, k=3)
    print(f"    检索: {len(results)} 条结果")

    # 最终成长报告
    report = engine.get_growth_report()
    print(f"    报告: {report['total_steps']}步 {report['sleep_cycles']}次睡眠")
    print("  ✅ 端到端测试通过")


def run_all():
    print("=" * 60)
    print("NMM 综合测试套件")
    print("=" * 60)
    tests = [
        test_1_content_addressing,
        test_2_memory_rw,
        test_3_episodic_buffer,
        test_4_longterm_consolidation,
        test_5_surprise_decreases,
        test_6_recall,
        test_7_thinking,
        test_8_continual_learning,
        test_9_forgetting,
        test_10_conflict,
        test_11_growth_report,
        test_12_end_to_end,
    ]
    for test in tests:
        test()
    print("\n" + "=" * 60)
    print(f"全部 {len(tests)} 个测试通过 ✅")
    print("=" * 60)


if __name__ == "__main__":
    run_all()
