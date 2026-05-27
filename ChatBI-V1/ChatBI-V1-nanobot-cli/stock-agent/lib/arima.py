import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from lib.constants import ARIMA_ORDER, DEFAULT_FORECAST_DAYS
from lib.db import fetch_stock_close_history


def build_forecast_dates(last_trade_date: str, n: int) -> pd.DatetimeIndex:
    last_dt = pd.to_datetime(last_trade_date, format="%Y%m%d")
    return pd.bdate_range(start=last_dt + pd.Timedelta(days=1), periods=n)


def run_arima_forecast(close_series: pd.Series, n: int) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ARIMA(close_series.astype(float), order=ARIMA_ORDER)
        fitted = model.fit()
    return pd.Series(fitted.forecast(steps=n), dtype=float)


def run_arima_stock(
    ts_code: str,
    n: int = DEFAULT_FORECAST_DAYS,
    database: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    if n <= 0:
        raise ValueError("预测天数 n 必须为正整数")
    n = min(n, 60)

    hist_df = fetch_stock_close_history(ts_code, database)
    stock_name = hist_df["name"].iloc[0]
    pred_values = run_arima_forecast(hist_df["close"].reset_index(drop=True), n)
    last_trade_date = str(hist_df["trade_date"].iloc[-1])

    forecast_df = pd.DataFrame(
        {
            "ts_code": ts_code,
            "name": stock_name,
            "forecast_date": build_forecast_dates(last_trade_date, n).strftime("%Y%m%d"),
            "predicted_close": np.round(pred_values.values, 2),
        }
    )

    parts = [
        f"**ARIMA{ARIMA_ORDER} 股价预测**",
        f"- 标的：{stock_name}（{ts_code}）",
        f"- 训练区间：{hist_df['trade_date'].iloc[0]} ～ {last_trade_date}（共 {len(hist_df)} 个交易日）",
        f"- 预测未来 {n} 个交易日收盘价（工作日近似，非严格 A 股交易日历）",
        "",
        "**预测结果**",
        forecast_df.to_markdown(index=False),
        "",
        "*免责声明：模型输出仅供参考，不构成投资建议。*",
    ]
    return hist_df, forecast_df, parts
