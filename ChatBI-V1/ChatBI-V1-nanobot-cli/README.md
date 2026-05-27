# ChatBI-V1-nanobot-cli

基于 [nanobot](F:\01.Agent\ChatBI\nanobot-main) 的股票查询助手 CLI，功能对标 `assistant_stock_bot-3.py`。

## 目录

```text
ChatBI-V1-nanobot-cli/
├── stock-agent/          # nanobot workspace
│   ├── agent.py          # 入口
│   ├── config.json
│   ├── AGENTS.md
│   ├── faq.txt
│   ├── lib/              # 业务逻辑
│   ├── tools/            # exc_sql / arima_stock / boll_detection
│   ├── skills/
│   ├── sessions/
│   └── image_show/       # 图表输出
└── requirements.txt
```

## 环境

- Python 3.10+
- `nanobot-main` 路径：`F:\01.Agent\ChatBI\nanobot-main`（或通过 `NANOBOT_ROOT` 指定）
- 环境变量：
  - `DASHSCOPE_API_KEY`（必填）
  - `MYSQL_HOST` / `MYSQL_PORT` / `MYSQL_USER` / `MYSQL_PASSWORD` / `MYSQL_DATABASE`

## 安装与运行

```powershell
cd F:\01.Agent\ChatBI\ChatBI-V1\ChatBI-V1-nanobot-cli
# 建议使用 ChatBI-V1 的 .venv 或新建虚拟环境
pip install -r requirements.txt
# nanobot 依赖请按 nanobot-main 文档安装

cd stock-agent
python agent.py "检测贵州茅台近一年布林带超买和超卖日期"
```

## 工具

| 工具 | 说明 |
|------|------|
| `exc_sql` | MySQL 查询 + 预览/描述统计 + 图表 |
| `arima_stock` | ARIMA(5,1,5) 预测未来 n 日收盘价 |
| `boll_detection` | 布林带 20 日 + 2σ 超买/超卖检测 |

## 与 qwen-agent 版关系

- `assistant_stock_bot-3.py`：Gradio WebUI + qwen-agent
- 本项目：nanobot CLI + Skills，便于后续接入 `ChatBI-V1-nanobot-cli` 独立前端（FastAPI/SSE 等）
