"""
股票查询助手 v3：在 v2 基础上增加布林带超买/超卖检测工具 boll_detection。

环境变量：
  DASHSCOPE_API_KEY  - 通义千问 API Key（必填）
  MYSQL_HOST / MYSQL_PORT / MYSQL_USER / MYSQL_PASSWORD / MYSQL_DATABASE
"""

import json
import os
import re
import time
import warnings
from datetime import datetime, timedelta

import dashscope
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qwen_agent.agents import Assistant
from qwen_agent.gui import WebUI
from qwen_agent.tools.base import BaseTool, register_tool
from sqlalchemy import create_engine, text
from statsmodels.tsa.arima.model import ARIMA

plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
    "SimSun",
    "Arial Unicode MS",
]
plt.rcParams["axes.unicode_minus"] = False

dashscope.api_key = os.getenv("DASHSCOPE_API_KEY", "")
dashscope.timeout = 30

ARIMA_ORDER = (5, 1, 5)
DEFAULT_FORECAST_DAYS = 5
BOLL_WINDOW = 20
BOLL_SIGMA = 2

system_prompt = """我是股票查询助手，可查询 MySQL 中 stock_prices 表的 A 股历史日线行情，并编写 SQL 回答问题。
也可使用 arima_stock 工具，基于近一年收盘价用 ARIMA(5,1,5) 预测未来 N 个交易日收盘价。
也可使用 boll_detection 工具，基于布林带（20日周期、2倍标准差）检测超买/超卖异常点。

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

当前库内主要标的：
- 贵州茅台  600519.SH
- 五粮液    000858.SZ
- 广发证券  000776.SZ
- 中芯国际  688981.SH

编写 SQL 时注意：
1. 列名 change 是 MySQL 保留字：SELECT 中必须写 `change`；ORDER BY 也要写 `change`。
2. 禁止使用 AS change 作为别名，请用 AS price_change。
3. trade_date 为字符串格式 YYYYMMDD，按日期比较可用 trade_date >= '20240101'。
4. 仅查询 stock_prices 表，不要虚构其他表。
5. 聚合、排序、LIMIT 按用户问题合理使用。
6. 统计分析必须以SQL实际返回全部数据为准。

arima_stock 工具说明：
- 必填参数 ts_code（如 600519.SH）；可选参数 n 为预测未来交易日天数，默认 5。
- 自动从本地 MySQL 读取截止今天近一年的收盘价，用 ARIMA(5,1,5) 建模并预测。
- 预测结果仅供分析参考，不构成投资建议。

boll_detection 工具说明：
- 必填参数 ts_code；可选 start_date、end_date（YYYYMMDD），默认检测截止今天近一年。
- 使用 20 日布林带 + 2σ：收盘价 > 上轨为超买，收盘价 < 下轨为超卖。
- 返回超买/超卖日期列表及布林带走势图。

每当 exc_sql、arima_stock 或 boll_detection 返回 markdown 表格和图片时，你必须原样输出工具返回的全部内容（包括图片 markdown），不要省略图片。
若 exc_sql 查询结果只有一行，工具仅返回表格、不含图表与描述统计。
若 exc_sql 为多行，工具会返回前10行+后10行预览（超过20行时中间省略）及描述统计。
"""

_last_df_dict = {}


def normalize_sql(sql: str) -> str:
    sql = re.sub(r"\bAS\s+change\b", "AS price_change", sql, flags=re.IGNORECASE)
    sql = re.sub(
        r"\bORDER\s+BY\s+change\b",
        "ORDER BY `change`",
        sql,
        flags=re.IGNORECASE,
    )
    return sql


def build_df_markdown(df: pd.DataFrame) -> str:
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
        parts.append(df.describe(include="all").to_markdown())

    return "\n\n".join(parts)


def get_session_id(kwargs):
    messages = kwargs.get("messages")
    if messages is not None:
        return id(messages)
    return None


def get_mysql_engine(database: str | None = None):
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


def normalize_date(date_str: str | None, default: str) -> str:
    """将日期规范为 YYYYMMDD。"""
    if not date_str:
        return default
    s = str(date_str).strip().replace("-", "").replace("/", "")
    if len(s) != 8 or not s.isdigit():
        raise ValueError(f"日期格式应为 YYYYMMDD，当前为: {date_str}")
    return s


def fetch_stock_prices(
    ts_code: str,
    start_date: str | None = None,
    end_date: str | None = None,
    database: str | None = None,
) -> pd.DataFrame:
    """从本地 MySQL stock_prices 表获取指定区间的收盘价序列。"""
    default_end = datetime.now().strftime("%Y%m%d")
    default_start = (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")
    start = normalize_date(start_date, default_start)
    end = normalize_date(end_date, default_end)
    if start > end:
        raise ValueError(f"start_date({start}) 不能晚于 end_date({end})")

    sql = text(
        """
        SELECT ts_code, name, trade_date, close
        FROM stock_prices
        WHERE ts_code = :ts_code
          AND trade_date >= :start_date
          AND trade_date <= :end_date
        ORDER BY trade_date ASC
        """
    )
    engine = get_mysql_engine(database)
    df = pd.read_sql(
        sql,
        engine,
        params={"ts_code": ts_code, "start_date": start, "end_date": end},
    )
    if df.empty:
        raise ValueError(
            f"未找到 {ts_code} 在 {start}～{end} 的行情数据，请确认 ts_code 与库内数据。"
        )
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"]).reset_index(drop=True)
    return df


def fetch_stock_close_history(ts_code: str, database: str | None = None) -> pd.DataFrame:
    """从本地 MySQL 获取截止今天近一年的收盘价（供 ARIMA 使用）。"""
    df = fetch_stock_prices(ts_code, database=database)
    if len(df) < 20:
        raise ValueError(
            f"{ts_code} 有效交易日不足（仅 {len(df)} 条），ARIMA(5,1,5) 至少需要约 20 个交易日。"
        )
    return df


def compute_bollinger(df: pd.DataFrame) -> pd.DataFrame:
    """计算 20 日、2σ 布林带，并标记超买/超卖。"""
    if len(df) < BOLL_WINDOW:
        raise ValueError(
            f"布林带计算至少需要 {BOLL_WINDOW} 个交易日，当前仅 {len(df)} 条。"
        )
    out = df.copy()
    out["boll_mid"] = out["close"].rolling(BOLL_WINDOW).mean()
    out["boll_std"] = out["close"].rolling(BOLL_WINDOW).std()
    out["boll_upper"] = out["boll_mid"] + BOLL_SIGMA * out["boll_std"]
    out["boll_lower"] = out["boll_mid"] - BOLL_SIGMA * out["boll_std"]

    valid = out["boll_mid"].notna()
    out["signal"] = ""
    out.loc[valid & (out["close"] > out["boll_upper"]), "signal"] = "超买"
    out.loc[valid & (out["close"] < out["boll_lower"]), "signal"] = "超卖"
    return out


def generate_boll_chart(df: pd.DataFrame, title: str, save_path: str) -> None:
    """绘制布林带及超买/超卖点。"""
    data = df.copy()
    data["dt"] = pd.to_datetime(data["trade_date"], format="%Y%m%d")

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(data["dt"], data["close"], label="收盘价", color="#1f77b4", linewidth=1.2)
    ax.plot(data["dt"], data["boll_mid"], label="中轨(MA20)", color="#2ca02c", linewidth=1)
    ax.plot(data["dt"], data["boll_upper"], label="上轨(+2σ)", color="#d62728", linestyle="--", linewidth=1)
    ax.plot(data["dt"], data["boll_lower"], label="下轨(-2σ)", color="#9467bd", linestyle="--", linewidth=1)

    over = data[data["signal"] == "超买"]
    under = data[data["signal"] == "超卖"]
    if not over.empty:
        ax.scatter(
            over["dt"],
            over["close"],
            color="red",
            s=40,
            zorder=5,
            label=f"超买({len(over)})",
        )
    if not under.empty:
        ax.scatter(
            under["dt"],
            under["close"],
            color="green",
            s=40,
            zorder=5,
            label=f"超卖({len(under)})",
        )

    ax.set_title(title)
    ax.set_xlabel("日期")
    ax.set_ylabel("价格")
    ax.legend(loc="best")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def run_arima_forecast(close_series: pd.Series, n: int) -> pd.Series:
    """ARIMA(5,1,5) 拟合并预测未来 n 个交易日。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ARIMA(close_series.astype(float), order=ARIMA_ORDER)
        fitted = model.fit()
    forecast = fitted.forecast(steps=n)
    return pd.Series(forecast, dtype=float)


def build_forecast_dates(last_trade_date: str, n: int) -> pd.DatetimeIndex:
    last_dt = pd.to_datetime(last_trade_date, format="%Y%m%d")
    return pd.bdate_range(start=last_dt + pd.Timedelta(days=1), periods=n)


def generate_arima_chart(
    history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    title: str,
    save_path: str,
) -> None:
    hist = history_df.copy()
    hist["dt"] = pd.to_datetime(hist["trade_date"], format="%Y%m%d")
    fc = forecast_df.copy()
    fc["dt"] = pd.to_datetime(fc["forecast_date"], format="%Y%m%d")

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(hist["dt"], hist["close"], label="历史收盘价", color="#1f77b4", linewidth=1.5)
    ax.plot(
        fc["dt"],
        fc["predicted_close"],
        label="ARIMA预测",
        color="#ff7f0e",
        linewidth=2,
        marker="o",
        markersize=4,
    )
    ax.axvline(hist["dt"].iloc[-1], color="gray", linestyle="--", alpha=0.6, label="预测起点")
    ax.set_title(title)
    ax.set_xlabel("日期")
    ax.set_ylabel("收盘价")
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


@register_tool("exc_sql")
class ExcSQLTool(BaseTool):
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
        if len(df) == 1:
            return md

        save_dir = os.path.join(os.path.dirname(__file__), "image_show")
        os.makedirs(save_dir, exist_ok=True)
        filename = f"stock_{int(time.time() * 1000)}.png"
        save_path = os.path.join(save_dir, filename)
        generate_chart_png(df, save_path)
        img_md = f"![行情图]({os.path.join('image_show', filename)})"
        return f"{md}\n\n{img_md}"


@register_tool("arima_stock")
class ArimaStockTool(BaseTool):
    description = (
        "使用 ARIMA(5,1,5) 对指定股票未来 N 个交易日收盘价进行预测；"
        "从本地 MySQL 读取截止今天近一年历史收盘价建模"
    )
    parameters = [
        {
            "name": "ts_code",
            "type": "string",
            "description": "股票 TS 代码，如 600519.SH（必填）",
            "required": True,
        },
        {
            "name": "n",
            "type": "integer",
            "description": f"预测未来交易日天数，默认 {DEFAULT_FORECAST_DAYS}",
            "required": False,
        },
    ]

    def call(self, params: str, **kwargs) -> str:
        args = json.loads(params)
        ts_code = args.get("ts_code", "").strip()
        if not ts_code:
            raise ValueError("ts_code 为必填参数")

        n = int(args.get("n", DEFAULT_FORECAST_DAYS))
        if n <= 0:
            raise ValueError("预测天数 n 必须为正整数")
        if n > 60:
            n = 60

        database = args.get("database")
        print(f"arima_stock ts_code={ts_code}, n={n}")

        hist_df = fetch_stock_close_history(ts_code, database)
        stock_name = hist_df["name"].iloc[0]
        close_series = hist_df["close"].reset_index(drop=True)

        pred_values = run_arima_forecast(close_series, n)
        last_trade_date = str(hist_df["trade_date"].iloc[-1])
        forecast_dates = build_forecast_dates(last_trade_date, n)

        forecast_df = pd.DataFrame(
            {
                "ts_code": ts_code,
                "name": stock_name,
                "forecast_date": forecast_dates.strftime("%Y%m%d"),
                "predicted_close": np.round(pred_values.values, 2),
            }
        )

        start_date = str(hist_df["trade_date"].iloc[0])
        end_date = last_trade_date
        parts = [
            f"**ARIMA{ARIMA_ORDER} 股价预测**",
            f"- 标的：{stock_name}（{ts_code}）",
            f"- 训练区间：{start_date} ～ {end_date}（共 {len(hist_df)} 个交易日）",
            f"- 预测未来 {n} 个交易日收盘价（结果为工作日近似，非严格交易日历）",
            "",
            "**预测结果**",
            forecast_df.to_markdown(index=False),
            "",
            "*免责声明：模型输出仅供参考，不构成投资建议。*",
        ]

        save_dir = os.path.join(os.path.dirname(__file__), "image_show")
        os.makedirs(save_dir, exist_ok=True)
        filename = f"arima_{ts_code.replace('.', '_')}_{int(time.time() * 1000)}.png"
        save_path = os.path.join(save_dir, filename)
        generate_arima_chart(
            hist_df,
            forecast_df,
            f"{stock_name} ARIMA{ARIMA_ORDER} 预测",
            save_path,
        )
        img_md = f"![ARIMA预测图]({os.path.join('image_show', filename)})"
        return "\n\n".join(parts) + f"\n\n{img_md}"


@register_tool("boll_detection")
class BollDetectionTool(BaseTool):
    description = (
        "使用布林带（20日周期、2倍标准差）检测股票超买/超卖异常点；"
        "从本地 MySQL 读取行情，默认检测近一年，可自定义日期区间"
    )
    parameters = [
        {
            "name": "ts_code",
            "type": "string",
            "description": "股票 TS 代码，如 600519.SH（必填）",
            "required": True,
        },
        {
            "name": "start_date",
            "type": "string",
            "description": "开始日期 YYYYMMDD，默认截止今天近一年",
            "required": False,
        },
        {
            "name": "end_date",
            "type": "string",
            "description": "结束日期 YYYYMMDD，默认今天",
            "required": False,
        },
    ]

    def call(self, params: str, **kwargs) -> str:
        args = json.loads(params)
        ts_code = args.get("ts_code", "").strip()
        if not ts_code:
            raise ValueError("ts_code 为必填参数")

        start_date = args.get("start_date")
        end_date = args.get("end_date")
        database = args.get("database")
        print(f"boll_detection ts_code={ts_code}, start={start_date}, end={end_date}")

        raw_df = fetch_stock_prices(ts_code, start_date, end_date, database)
        stock_name = raw_df["name"].iloc[0]
        boll_df = compute_bollinger(raw_df)

        range_start = str(boll_df["trade_date"].iloc[0])
        range_end = str(boll_df["trade_date"].iloc[-1])

        signal_cols = [
            "trade_date",
            "close",
            "boll_upper",
            "boll_mid",
            "boll_lower",
            "signal",
        ]
        overbought = boll_df[boll_df["signal"] == "超买"][signal_cols].copy()
        oversold = boll_df[boll_df["signal"] == "超卖"][signal_cols].copy()

        for frame in (overbought, oversold):
            for col in ("close", "boll_upper", "boll_mid", "boll_lower"):
                frame[col] = frame[col].round(2)

        parts = [
            f"**布林带异常检测（{BOLL_WINDOW}日 + {BOLL_SIGMA}σ）**",
            f"- 标的：{stock_name}（{ts_code}）",
            f"- 检测区间：{range_start} ～ {range_end}（共 {len(boll_df)} 个交易日）",
            f"- 超买（收盘价 > 上轨）：{len(overbought)} 次",
            f"- 超卖（收盘价 < 下轨）：{len(oversold)} 次",
            "",
        ]

        if overbought.empty:
            parts.append("**超买日期**：未检测到")
        else:
            parts.append("**超买日期**")
            parts.append(overbought.to_markdown(index=False))

        parts.append("")
        if oversold.empty:
            parts.append("**超卖日期**：未检测到")
        else:
            parts.append("**超卖日期**")
            parts.append(oversold.to_markdown(index=False))

        save_dir = os.path.join(os.path.dirname(__file__), "image_show")
        os.makedirs(save_dir, exist_ok=True)
        filename = f"boll_{ts_code.replace('.', '_')}_{int(time.time() * 1000)}.png"
        save_path = os.path.join(save_dir, filename)
        generate_boll_chart(
            boll_df,
            f"{stock_name} 布林带{BOLL_WINDOW}日+{BOLL_SIGMA}σ",
            save_path,
        )
        img_md = f"![布林带检测图]({os.path.join('image_show', filename)})"
        return "\n\n".join(parts) + f"\n\n{img_md}"


def generate_chart_png(df_sql: pd.DataFrame, save_path: str) -> None:
    if df_sql.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "无数据", ha="center", va="center")
        plt.savefig(save_path)
        plt.close()
        return

    df = df_sql.copy()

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
    bot = Assistant(
        llm=llm_cfg,
        name="股票查询助手",
        description="A股历史行情查询、ARIMA预测、布林带异常检测",
        system_message=system_prompt,
        function_list=["exc_sql", "arima_stock", "boll_detection"],
        files=["faq.txt"],
    )
    print("股票查询助手 v3 初始化成功！")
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
            "检测贵州茅台近一年布林带超买和超卖日期",
            "用 ARIMA 预测中芯国际未来 5 个交易日收盘价",
            "检测五粮液 2025 年上半年布林带异常点",
        ]
    }
    print("Web 界面准备就绪，正在启动服务...")
    WebUI(bot, chatbot_config=chatbot_config).run()


if __name__ == "__main__":
    app_gui()
