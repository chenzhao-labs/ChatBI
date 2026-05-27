"""
使用 Tushare 获取指定股票历史日线行情，按交易日期升序写入 Excel。
环境变量 TUSHARE_TOKEN 需已设置。
"""

import os
from datetime import datetime

import pandas as pd
import tushare as ts

# ts_code -> 股票名称
STOCKS = {
    "600519.SH": "贵州茅台",
    "000858.SZ": "五粮液",
    "000776.SZ": "广发证券",
    "688981.SH": "中芯国际",
}

START_DATE = "20200101"
OUTPUT_FILE = "stock_prices.xlsx"
SHEET_NAME = "历史行情"


def main() -> None:
    token = os.environ.get("TUSHARE_TOKEN")
    if not token:
        raise RuntimeError("请设置环境变量 TUSHARE_TOKEN")

    end_date = datetime.now().strftime("%Y%m%d")

    ts.set_token(token)
    pro = ts.pro_api()

    frames: list[pd.DataFrame] = []
    for ts_code, name in STOCKS.items():
        df = pro.daily(
            ts_code=ts_code,
            start_date=START_DATE,
            end_date=end_date,
        )
        if df is None or df.empty:
            print(f"警告: {name}({ts_code}) 无数据")
            continue
        df = df.copy()
        df["name"] = name
        frames.append(df)

    if not frames:
        raise RuntimeError("未获取到任何行情数据")

    result = pd.concat(frames, ignore_index=True)
    # Tushare 默认按日期降序，统一按交易日期升序
    result = result.sort_values(["trade_date", "ts_code"], ascending=[True, True])
    result = result.reset_index(drop=True)

    # 列顺序：名称靠前便于阅读
    cols = ["ts_code", "name", "trade_date"] + [
        c for c in result.columns if c not in ("ts_code", "name", "trade_date")
    ]
    result = result[cols]

    result.to_excel(OUTPUT_FILE, sheet_name=SHEET_NAME, index=False, engine="openpyxl")
    print(f"已保存 {len(result)} 行到 {OUTPUT_FILE}（工作表: {SHEET_NAME}）")


if __name__ == "__main__":
    main()
