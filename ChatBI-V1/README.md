# ChatBI-V1 — 股票投研智能问答机器人

基于 LLM（通义千问 qwen-max）的 A 股行情自然语言查询与分析系统。支持 SQL 查询、ARIMA 预测、布林带异常检测，自动生成可视化图表。

## 功能

- **自然语言 → SQL**：用中文查询 `stock_prices` 表的 OHLCV 行情数据，自动修正 MySQL 保留字
- **ARIMA 预测**：ARIMA(5,1,5) 建模预测未来 N 个交易日收盘价
- **布林带检测**：20 日 + 2σ 超买/超卖异常点检测
- **自动可视化**：折线图、柱状图、布林带走势图、ARIMA 预测对比图
- **RAG 知识库**：FAQ 注入（涨跌幅对比公式等 SOP）
- **自动化评测**：61 条标准评测集，7 维加权打分，通过率 95.1%

## 核心指标（评测结果）

| 指标 | 数值 |
|------|------|
| 用例数 | 61 |
| 通过率 | 95.1% |
| 查询准确率 | 95.1% |
| 回答匹配度 | 99.3% |
| 实体命中率 | 100% |
| 平均时延 | 35s |

## 项目结构

```
ChatBI-V1/
├── assistant_stock_bot-3.py          # 主版本：exc_sql + ARIMA + 布林带
├── assistant_stock_bot-2.py          # v2：exc_sql + ARIMA
├── assistant_stock_bot.py            # v1：仅 exc_sql
├── assistant_ticket_bot-3.py         # 门票助手（Universal Studios 订单分析）
├── fetch_stock_prices.py             # 数据采集（Tushare → Excel）
├── stock_bot_evaluator.py            # 自动化评测框架
├── faq.txt                           # RAG 知识库
├── stock_prices.xlsx                 # 行情原始数据（4 只股票）
├── eval/
│   └── stock_eval_dataset.json       # 61 条评测用例
├── eval_reports/                     # 评测报告输出
├── image_show/                       # 运行时生成的图表
├── ChatBI-V1-nanobot-cli/            # nanobot 引擎复刻版
│   └── stock-agent/
│       ├── agent.py                  # CLI 入口
│       ├── config.json
│       ├── lib/                      # 业务逻辑
│       └── tools/                    # exc_sql / arima_stock / boll_detection
└── CASE-nanobot使用/                 # nanobot 参考案例（content-builder 等）
```

## 数据

4 只 A 股的历史日线行情（2020 年起），含开盘价、最高价、最低价、收盘价、涨跌幅、成交量、成交额：

| 股票 | TS 代码 |
|------|---------|
| 贵州茅台 | 600519.SH |
| 五粮液 | 000858.SZ |
| 广发证券 | 000776.SZ |
| 中芯国际 | 688981.SH |

## 快速开始

### 环境要求

- Python 3.10+
- MySQL（需预先建表并导入 `stock_prices.xlsx`）
- [DashScope API Key](https://dashscope.console.aliyun.com/)

### 安装

```bash
pip install -r requirements.txt
```

### 配置

设置环境变量：

```bash
export DASHSCOPE_API_KEY="sk-xxx"
export MYSQL_HOST="localhost"
export MYSQL_PORT="3306"
export MYSQL_USER="root"
export MYSQL_PASSWORD="your_password"
export MYSQL_DATABASE="stock_price"
```

### 数据库建表与导入

```sql
CREATE TABLE stock_prices (
    id           BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    ts_code      VARCHAR(16)     NOT NULL,
    name         VARCHAR(32)     NOT NULL,
    trade_date   VARCHAR(10)     NOT NULL,
    open         DECIMAL(12, 2),
    high         DECIMAL(12, 2),
    low          DECIMAL(12, 2),
    close        DECIMAL(12, 2),
    pre_close    DECIMAL(12, 2),
    `change`     DECIMAL(12, 2),
    pct_chg      DECIMAL(10, 4),
    vol          DECIMAL(16, 2),
    amount       DECIMAL(20, 2),
    PRIMARY KEY (id),
    INDEX idx_ts_code (ts_code),
    INDEX idx_trade_date (trade_date)
);
```

将 `stock_prices.xlsx` 导入该表。或用 `fetch_stock_prices.py` 通过 Tushare 重新拉取：

```bash
export TUSHARE_TOKEN="your_token"
python fetch_stock_prices.py
```

### 运行

**Web 界面（Gradio）**：

```bash
python assistant_stock_bot-3.py
```

**终端交互模式**：将 `app_gui()` 改为 `app_tui()` 后运行。

**nanobot CLI 版**：

```bash
cd ChatBI-V1-nanobot-cli/stock-agent
python agent.py "检测贵州茅台近一年布林带超买和超卖日期"
```

### 示例提问

- 查询贵州茅台 2025 年 1 月每个交易日的收盘价
- 对比贵州茅台和五粮液 2025 年上半年的平均收盘价
- 用 ARIMA 预测中芯国际未来 5 个交易日收盘价
- 检测五粮液近一年布林带超买和超卖日期
- 先查广发证券 2025 年 4 月均价再用 ARIMA 预测未来 5 日

## 工具详述

### exc_sql

执行 SQL 查询 stock_prices 表，自动修正 MySQL 保留字 `change` 的语法问题（`AS change` → `AS price_change`，`` ORDER BY `change` ``），返回 Markdown 表格 + 描述统计 + 图表。单行结果仅返回表格；多行返回首尾预览 + 图表。

### arima_stock

从 MySQL 拉取近一年收盘价，用 ARIMA(5,1,5) 建模，预测未来 N 个交易日（默认 5 天，上限 60 天），输出预测表 + 历史走势对比图。需要至少 20 个有效交易日。

### boll_detection

20 日简单移动均线 + 2 倍标准差布林带，标记收盘价突破上轨（超买）或下轨（超卖）的日期，输出异常列表 + 布林带走势图（标注超买/超卖点）。

## 评测

```bash
# 全量评测
python stock_bot_evaluator.py

# 仅跑前 5 条（调试）
python stock_bot_evaluator.py --limit 5

# 指定用例
python stock_bot_evaluator.py --ids sql_001,arima_001
```

评测维度：

| 维度 | 权重 | 说明 |
|------|------|------|
| 工具路由 | 25% | 期望工具是否正确调用 |
| 关键词匹配 | 25% | 回答是否覆盖期望关键词 |
| 响应成功 | 15% | 是否有有效回答 |
| 工具执行 | 10% | 工具是否执行无报错 |
| 实体命中 | 10% | 股票代码/名称是否出现 |
| SQL 结构 | 10% | SQL 是否包含期望子句 |
| 无幻觉 | 5% | 是否出现禁忌词 |

通过阈值：综合分 ≥ 65%，且响应成功、工具无报错。

## 技术栈

- **LLM**：通义千问 qwen-max（DashScope API）
- **Agent 框架**：qwen-agent / nanobot
- **数据库**：MySQL + SQLAlchemy + pymysql
- **数据分析**：pandas、numpy、statsmodels (ARIMA)
- **可视化**：matplotlib
- **数据采集**：Tushare

## 两条技术路线

| | qwen-agent 版 | nanobot 版 |
|---|---|---|
| 文件 | `assistant_stock_bot-3.py` | `ChatBI-V1-nanobot-cli/` |
| UI | Gradio WebUI / TUI | CLI |
| 定位 | 快速原型演示 | 面向独立前端（FastAPI/SSE） |

## License

MIT
