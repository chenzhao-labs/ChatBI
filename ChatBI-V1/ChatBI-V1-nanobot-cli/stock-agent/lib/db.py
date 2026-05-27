import os
from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import create_engine, text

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
    return df.dropna(subset=["close"]).reset_index(drop=True)


def fetch_stock_close_history(ts_code: str, database: str | None = None) -> pd.DataFrame:
    df = fetch_stock_prices(ts_code, database=database)
    if len(df) < 20:
        raise ValueError(
            f"{ts_code} 有效交易日不足（仅 {len(df)} 条），ARIMA(5,1,5) 至少需要约 20 个交易日。"
        )
    return df
