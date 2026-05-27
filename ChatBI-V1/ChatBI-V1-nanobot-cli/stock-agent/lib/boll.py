import pandas as pd

from lib.constants import BOLL_SIGMA, BOLL_WINDOW
from lib.db import fetch_stock_prices


def compute_bollinger(df: pd.DataFrame) -> pd.DataFrame:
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


def run_boll_detection(
    ts_code: str,
    start_date: str | None = None,
    end_date: str | None = None,
    database: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    raw_df = fetch_stock_prices(ts_code, start_date, end_date, database)
    stock_name = raw_df["name"].iloc[0]
    boll_df = compute_bollinger(raw_df)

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
        f"- 检测区间：{boll_df['trade_date'].iloc[0]} ～ {boll_df['trade_date'].iloc[-1]}（共 {len(boll_df)} 个交易日）",
        f"- 超买（收盘价 > 上轨）：{len(overbought)} 次",
        f"- 超卖（收盘价 < 下轨）：{len(oversold)} 次",
        "",
    ]
    if overbought.empty:
        parts.append("**超买日期**：未检测到")
    else:
        parts.extend(["**超买日期**", overbought.to_markdown(index=False)])

    parts.append("")
    if oversold.empty:
        parts.append("**超卖日期**：未检测到")
    else:
        parts.extend(["**超卖日期**", oversold.to_markdown(index=False)])

    return boll_df, parts
