#!/usr/bin/env python3
"""NMM 记忆服务器 — 启动入口

用法：
  python3 nmm-server.py
  python3 nmm-server.py --port 8765
  
REST API:
  GET  /status        → 系统状态
  POST /remember      → {text: "..."} 存入记忆
  GET  /recall?q=...  → 检索记忆
  POST /sleep         → 睡眠巩固
  GET  /concepts      → 查看概念
  POST /reset         → 重置记忆
"""

import sys, os

# ── 自动找到 torch ──
_AUTO_VENV = "/home/asus/.hermes/hermes-agent/venv"
try:
    import torch
except ModuleNotFoundError:
    # 检查 Hermes venv 是否有 torch
    venv_python = os.path.join(_AUTO_VENV, "bin", "python3")
    if os.path.exists(venv_python):
        print("[nmm] torch 未在当前环境找到, 自动切换到 Hermes venv...")
        os.execvp(venv_python, [venv_python] + sys.argv)
    else:
        print("[nmm] 请先安装 torch: pip3 install torch")
        print(f"[nmm] 或使用: {_AUTO_VENV}/bin/python3 nmm-server.py")
        sys.exit(1)

# 防止 CUDA 旧驱动导致 torch 初始化超时
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import warnings
warnings.filterwarnings('ignore', '.*CUDA initialization.*')

from nmm.server import start_server

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="NMM 记忆服务器")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8765, help="监听端口")
    parser.add_argument("--episodic", type=int, default=256, help="情景缓冲容量")
    parser.add_argument("--longterm", type=int, default=512, help="长期记忆槽数")
    parser.add_argument("--concepts", type=int, default=32, help="概念数量")
    args = parser.parse_args()

    start_server(
        host=args.host,
        port=args.port,
        input_dim=384,
        hidden_dim=512,
        episodic_size=args.episodic,
        longterm_size=args.longterm,
        concept_count=args.concepts,
    )
