#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
股票查询助手 -- nanobot 版（对标 assistant_stock_bot-3.py）

运行:
  python agent.py "查询贵州茅台2025年收盘价走势"
  python agent.py "用ARIMA预测中芯国际未来5日收盘价"
  python agent.py "检测五粮液近一年布林带超买超卖"
"""

import asyncio
import os
import sys
from pathlib import Path

# 工具在线程池中绘图，必须使用非 GUI 后端，避免 Tkinter 跨线程报错
os.environ.setdefault("MPLBACKEND", "Agg")

if sys.platform == "win32":
    os.environ.setdefault("PYTHONUTF8", "1")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

WORKSPACE = Path(__file__).resolve().parent
# F:\01.Agent\ChatBI\nanobot-main
NANOBOT_ROOT = Path(
    os.environ.get("NANOBOT_ROOT", str(WORKSPACE.parent.parent.parent / "nanobot-main"))
)

if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))
if str(NANOBOT_ROOT) not in sys.path:
    sys.path.insert(0, str(NANOBOT_ROOT))

from nanobot.agent.hook import AgentHook, AgentHookContext
from nanobot.agent.loop import AgentLoop
from nanobot.bus.queue import MessageBus
from nanobot.config.loader import load_config
from nanobot.nanobot import Nanobot, _make_provider

from tools import ArimaStockTool, BollDetectionTool, ExcSQLTool


class PrintHook(AgentHook):
    async def before_execute_tools(self, ctx: AgentHookContext) -> None:
        for tc in ctx.tool_calls:
            print(f"  >> {tc.name}: {str(tc.arguments)[:120]}")


def build_bot() -> Nanobot:
    dashscope_key = os.environ.get("DASHSCOPE_API_KEY", "")
    if not dashscope_key:
        print("[Error] 请设置环境变量 DASHSCOPE_API_KEY")
        sys.exit(1)

    config = load_config(WORKSPACE / "config.json")
    config.providers.dashscope.api_key = dashscope_key
    config.agents.defaults.workspace = str(WORKSPACE)

    provider = _make_provider(config)
    defaults = config.agents.defaults

    loop = AgentLoop(
        bus=MessageBus(),
        provider=provider,
        workspace=WORKSPACE,
        model=defaults.model,
        max_iterations=defaults.max_tool_iterations,
        context_window_tokens=defaults.context_window_tokens,
        max_tool_result_chars=defaults.max_tool_result_chars,
        web_config=config.tools.web,
        exec_config=config.tools.exec,
        restrict_to_workspace=False,
        timezone=defaults.timezone,
    )

    loop.tools.register(ExcSQLTool())
    loop.tools.register(ArimaStockTool())
    loop.tools.register(BollDetectionTool())

    return Nanobot(loop)


async def main():
    question = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else "检测贵州茅台近一年布林带超买和超卖日期"
    )

    print("\n股票查询助手 (nanobot)")
    print(f"Workspace: {WORKSPACE}")
    print(f"Nanobot:   {NANOBOT_ROOT}")
    print(f"Question:  {question}\n")

    bot = build_bot()
    result = await bot.run(question, session_key="stock:run", hooks=[PrintHook()])

    print(f"\n{'=' * 60}")
    print(result.content)
    print(f"{'=' * 60}")


if __name__ == "__main__":
    asyncio.run(main())
