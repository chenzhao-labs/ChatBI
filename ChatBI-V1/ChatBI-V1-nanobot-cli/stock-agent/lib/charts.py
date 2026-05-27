import time

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lib.constants import ARIMA_ORDER, BOLL_SIGMA, BOLL_WINDOW
from lib.paths import IMAGE_DIR

plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
    "SimSun",
    "Arial Unicode MS",
]
plt.rcParams["axes.unicode_minus"] = False


def ensure_image_dir() -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)


def new_chart_filename(prefix: str) -> tuple[str, str]:
    ensure_image_dir()
    filename = f"{prefix}_{int(time.time() * 1000)}.png"
    save_path = IMAGE_DIR / filename
    return str(save_path), f"image_show/{filename}"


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
            index=columns[0], columns=object_columns, values=num_columns, fill_value=0
        )
        bottoms = None
        for col in pivot_df.columns:
            ax.bar(pivot_df.index, pivot_df[col], bottom=bottoms, label=str(col))
            bottoms = pivot_df[col].copy() if bottoms is None else bottoms + pivot_df[col]
    else:
        bottom = np.zeros(len(df))
        for column in columns[1:]:
            if pd.api.types.is_numeric_dtype(df[column]):
                ax.bar(x, df[column], bottom=bottom, label=str(column))
                bottom += df[column].fillna(0).values
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in df[columns[0]]], rotation=45)

    ax.legend()
    ax.set_title("股票统计")
    ax.set_xlabel(str(columns[0]))
    ax.set_ylabel("数值")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def generate_arima_chart(
    history_df: pd.DataFrame, forecast_df: pd.DataFrame, title: str, save_path: str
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


def generate_boll_chart(df: pd.DataFrame, title: str, save_path: str) -> None:
    data = df.copy()
    data["dt"] = pd.to_datetime(data["trade_date"], format="%Y%m%d")

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(data["dt"], data["close"], label="收盘价", color="#1f77b4", linewidth=1.2)
    ax.plot(data["dt"], data["boll_mid"], label="中轨(MA20)", color="#2ca02c", linewidth=1)
    ax.plot(
        data["dt"], data["boll_upper"], label="上轨(+2σ)", color="#d62728", linestyle="--", linewidth=1
    )
    ax.plot(
        data["dt"], data["boll_lower"], label="下轨(-2σ)", color="#9467bd", linestyle="--", linewidth=1
    )

    over = data[data["signal"] == "超买"]
    under = data[data["signal"] == "超卖"]
    if not over.empty:
        ax.scatter(over["dt"], over["close"], color="red", s=40, zorder=5, label=f"超买({len(over)})")
    if not under.empty:
        ax.scatter(under["dt"], under["close"], color="green", s=40, zorder=5, label=f"超卖({len(under)})")

    ax.set_title(title)
    ax.set_xlabel("日期")
    ax.set_ylabel("价格")
    ax.legend(loc="best")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
