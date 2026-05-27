"""
股票查询助手：基于 qwen-agent + MySQL stock_prices 表，自然语言查行情并可视化。

环境变量：
  DASHSCOPE_API_KEY  - 通义千问 API Key（必填）
  MYSQL_HOST         - 默认 localhost
  MYSQL_PORT         - 默认 3306
  MYSQL_USER         - 数据库用户名（必填）
  MYSQL_PASSWORD     - 数据库密码（必填）
  MYSQL_DATABASE     - 数据库名（必填，需已执行 stock_prices.sql 并导入数据）
"""

import os
import re
import time

import dashscope
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qwen_agent.agents import Assistant
from qwen_agent.gui import WebUI
from qwen_agent.tools.base import BaseTool, register_tool
from sqlalchemy import create_engine, text

plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
    "SimSun",
    "Arial Unicode MS",
]
plt.rcParams["axes.unicode_minus"] = False

dashscope.api_key = os.getenv("DASHSCOPE_API_KEY", "")
dashscope.timeout = 30

# ====== 股票助手 system prompt ======
system_prompt = """我是股票查询助手，可查询 MySQL 中 stock_prices 表的 A 股历史日线行情，并编写 SQL 回答问题。

表结构如下：
CREATE TABLE stock_prices (
    id           BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '自增主键',
    ts_code      VARCHAR(16)     NOT NULL COMMENT 'TS代码，如 600519.SH',
    name         VARCHAR(32)     NOT NULL COMMENT '股票名称',
    trade_date   VARCHAR(10)     NOT NULL COMMENT '交易日期 YYYYMMDD',
    open         DECIMAL(12, 2)  NULL COMMENT '开盘价',
    high         DECIMAL(12, 2)  NULL COMMENT '最高价',
    low          DECIMAL(12, 2)  NULL COMMENT '最低价',
    close        DECIMAL(12, 2)  NULL COMMENT '收盘价',
    pre_close    DECIMAL(12, 2)  NULL COMMENT '昨收价',
    `change`     DECIMAL(12, 2)  NULL COMMENT '涨跌额',
    pct_chg      DECIMAL(10, 4)  NULL COMMENT '涨跌幅(%)',
    vol          DECIMAL(16, 2)  NULL COMMENT '成交量(手)',
    amount       DECIMAL(20, 2)  NULL COMMENT '成交额(千元)'
);

当前库内主要标的（可用 name 或 ts_code 筛选）：
- 贵州茅台  600519.SH
- 五粮液    000858.SZ
- 广发证券  000776.SZ
- 中芯国际  688981.SH

编写 SQL 时注意：
1. 列名 change 是 MySQL 保留字：SELECT 中必须写 `change`；ORDER BY 也要写 `change`。
2. 禁止使用 AS change 作为别名（change 是保留字会语法报错），请用 AS price_change。
3. trade_date 为字符串格式 YYYYMMDD，按日期比较可用 trade_date >= '20240101'。
4. 仅查询 stock_prices 表，不要虚构其他表。
5. 聚合、排序、LIMIT 按用户问题合理使用。
6. 统计分析必须以SQL实际返回全部数据为准，不得凭空判定缺失标的；表格包含两只股票数据就如实说明双股数据均存在。

每当 exc_sql 工具返回 markdown 表格和图片时，你必须原样输出工具返回的全部内容（包括图片 markdown），不要只总结表格，也不要省略图片。
若查询结果只有一行，工具仅返回表格、不含图表与描述统计，请直接展示表格即可。
若为多行，工具会返回前10行+后10行预览（超过20行时中间省略）及描述统计，请结合统计信息回答。
"""

_last_df_dict = {}


def normalize_sql(sql: str) -> str:
    """修正 MySQL 保留字 change 导致的常见 SQL 语法问题。"""
    # AS change -> AS price_change（别名未加反引号会触发 1064）
    sql = re.sub(r"\bAS\s+change\b", "AS price_change", sql, flags=re.IGNORECASE)
    # ORDER BY change -> ORDER BY `change`
    sql = re.sub(
        r"\bORDER\s+BY\s+change\b",
        "ORDER BY `change`",
        sql,
        flags=re.IGNORECASE,
    )
    return sql


def build_df_markdown(df: pd.DataFrame) -> str:
    """生成含首尾预览与描述统计的 Markdown，供模型综合理解查询结果。"""
    n, col_n = len(df), len(df.columns)
    parts = [f"**查询结果概览**：共 {n} 行 × {col_n} 列"]

    if n == 0:
        parts.append("（无数据）")
        return "\n\n".join(parts)

    if n <= 10:
        parts.append("**数据明细**")
        parts.append(df.to_markdown(index=False))
    elif n <= 20:
        parts.append(f"**数据明细**（共 {n} 行，全部展示）")
        parts.append(df.to_markdown(index=False))
    else:
        parts.append("**数据预览（前10行）**")
        parts.append(df.head(10).to_markdown(index=False))
        parts.append(f"*（中间省略 {n - 20} 行）*")
        parts.append("**数据预览（后10行）**")
        parts.append(df.tail(10).to_markdown(index=False))

    if n > 1:
        parts.append("**描述统计**")
        desc = df.describe(include="all")
        parts.append(desc.to_markdown())

    return "\n\n".join(parts)


def get_session_id(kwargs):
    messages = kwargs.get("messages")
    if messages is not None:
        return id(messages)
    return None


def get_mysql_engine(database: str | None = None):
    """从环境变量构建 MySQL 连接。"""
    host = os.getenv("MYSQL_HOST", "localhost")
    port = os.getenv("MYSQL_PORT", "your_MySQL_port")
    user = os.getenv("MYSQL_USER","root")
    password = os.getenv("MYSQL_PASSWORD","your_password")
    db = database or os.getenv("MYSQL_DATABASE","your_database_name")

    if not user or not password or not db:
        raise RuntimeError(
            "请设置环境变量 MYSQL_USER、MYSQL_PASSWORD、MYSQL_DATABASE"
        )

    url = (
        f"mysql+pymysql://{user}:{password}@{host}:{port}/{db}"
        "?charset=utf8mb4"
    )
    return create_engine(
        url,
        connect_args={"connect_timeout": 10},
        pool_size=10,
        max_overflow=20,
    )


@register_tool("exc_sql")
class ExcSQLTool(BaseTool):
    """执行 SQL 查询股票行情，并自动生成图表。"""

    description = "对 stock_prices 表执行 SQL 查询；多行结果返回表格并自动可视化，仅一行时只返回表格"
    parameters = [
        {
            "name": "sql_input",
            "type": "string",
            "description": "要执行的 SQL 语句",
            "required": True,
        }
    ]

    def call(self, params: str, **kwargs) -> str:
        import json

        session_id = get_session_id(kwargs)
        args = json.loads(params)
        sql_input = normalize_sql(args["sql_input"].strip())
        database = args.get("database")
        print("sql_input=", sql_input)

        engine = get_mysql_engine(database)
        df = pd.read_sql(text(sql_input), engine)
        print("df.shape=", df.shape)

        if session_id:
            _last_df_dict[session_id] = df

        md = build_df_markdown(df)

        # 仅一行时不生成可视化图表
        if len(df) == 1:
            return md

        save_dir = os.path.join(os.path.dirname(__file__), "image_show")
        os.makedirs(save_dir, exist_ok=True)
        filename = f"stock_{int(time.time() * 1000)}.png"
        save_path = os.path.join(save_dir, filename)
        generate_chart_png(df, save_path)
        img_md = f"![行情图]({os.path.join('image_show', filename)})"
        return f"{md}\n\n{img_md}"


def generate_chart_png(df_sql: pd.DataFrame, save_path: str) -> None:
    """根据查询结果自动选择折线图或柱状图。"""
    if df_sql.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "无数据", ha="center", va="center")
        plt.savefig(save_path)
        plt.close()
        return

    df = df_sql.copy()

    # 时间序列：含 trade_date 且含 close
    if "trade_date" in df.columns and "close" in df.columns:
        df["trade_date"] = df["trade_date"].astype(str)
        df = df.sort_values("trade_date")
        fig, ax = plt.subplots(figsize=(12, 6))
        group_col = next(
            (c for c in ("name", "ts_code") if c in df.columns and df[c].nunique() > 1),
            None,
        )
        if group_col:
            for key, grp in df.groupby(group_col):
                ax.plot(grp["trade_date"], grp["close"], marker="o", markersize=2, label=str(key))
            ax.legend()
        else:
            ax.plot(df["trade_date"], df["close"], marker="o", markersize=2, color="#1f77b4")
        ax.set_title("收盘价走势")
        ax.set_xlabel("交易日期")
        ax.set_ylabel("收盘价")
        step = max(1, len(df) // 10)
        ax.set_xticks(df["trade_date"].iloc[::step])
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        return

    # 通用柱状图（与门票助手类似）
    columns = df.columns.tolist()
    x = np.arange(len(df))
    object_columns = df.select_dtypes(include="O").columns.tolist()
    if columns[0] in object_columns:
        object_columns.remove(columns[0])
    num_columns = df.select_dtypes(exclude="O").columns.tolist()

    fig, ax = plt.subplots(figsize=(10, 6))
    if object_columns and num_columns:
        pivot_df = df.pivot_table(
            index=columns[0],
            columns=object_columns,
            values=num_columns,
            fill_value=0,
        )
        bottoms = None
        for col in pivot_df.columns:
            label_str = str(col).replace("%", "%%").replace("{", "{{").replace("}", "}}")
            ax.bar(pivot_df.index, pivot_df[col], bottom=bottoms, label=label_str)
            bottoms = pivot_df[col].copy() if bottoms is None else bottoms + pivot_df[col]
    else:
        bottom = np.zeros(len(df))
        for column in columns[1:]:
            if pd.api.types.is_numeric_dtype(df[column]):
                label_str = str(column).replace("%", "%%").replace("{", "{{").replace("}", "}}")
                ax.bar(x, df[column], bottom=bottom, label=label_str)
                bottom += df[column].fillna(0).values
        safe_labels = [
            str(v).replace("%", "%%").replace("{", "{{").replace("}", "}}")
            for v in df[columns[0]]
        ]
        ax.set_xticks(x)
        ax.set_xticklabels(safe_labels, rotation=45)

    ax.legend()
    ax.set_title("股票统计")
    ax.set_xlabel(str(columns[0]))
    ax.set_ylabel("数值")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def init_agent_service():
    llm_cfg = {
        "model": "qwen-max",
        "timeout": 30,
        "retry_count": 3,
    }
    function_list=["exc_sql",
                    {
                        "mcpServers": {
                            "tavily-mcp": {
                            "args": [
                                "-y",
                                "tavily-mcp@0.1.4"
                            ],
                            "autoApprove": [],
                            "command": "npx",
                            "env": {
                                "TAVILY_API_KEY": os.getenv("TAVILY_API_KEY")
                            }
                            }
                        }
                    }
    ]
    bot = Assistant(
        llm=llm_cfg,
        name="股票查询助手",
        description="A股历史行情查询与分析（贵州茅台、五粮液、广发证券、中芯国际）",
        system_message=system_prompt,
        function_list=["exc_sql"],
        files = ["faq.txt"] # 这里设置RAG知识库
    )
    print("股票查询助手初始化成功！")
    return bot


def app_tui():
    bot = init_agent_service()
    messages = []
    while True:
        try:
            query = input("user question: ").strip()
            file = input("file url (press enter if no file): ").strip()
            if not query:
                print("问题不能为空！")
                continue
            if not file:
                messages.append({"role": "user", "content": query})
            else:
                messages.append(
                    {"role": "user", "content": [{"text": query}, {"file": file}]}
                )
            print("正在处理您的请求...")
            response = []
            for response in bot.run(messages):
                print("bot response:", response)
            messages.extend(response)
        except Exception as e:
            print(f"处理请求时出错: {e}")


def app_gui():
    print("正在启动 Web 界面...")
    bot = init_agent_service()
    chatbot_config = {
        "prompt.suggestions": [
            "查询2025年全年贵州茅台的收盘价走势",
            "统计2025年4月广发证券的日均成交量",
            "对比2025年中芯国际和贵州茅台的涨跌幅",
        ]
    }
    print("Web 界面准备就绪，正在启动服务...")
    WebUI(bot, chatbot_config=chatbot_config).run()


if __name__ == "__main__":
    app_gui()
