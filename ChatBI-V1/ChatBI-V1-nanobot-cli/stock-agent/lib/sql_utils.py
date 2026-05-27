import re

import pandas as pd
from sqlalchemy import text

from lib.db import get_mysql_engine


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


def run_exc_sql(sql_input: str, database: str | None = None) -> tuple[pd.DataFrame, str]:
    sql_input = normalize_sql(sql_input.strip())
    engine = get_mysql_engine(database)
    df = pd.read_sql(text(sql_input), engine)
    return df, build_df_markdown(df)
