import asyncio
from typing import Any

from nanobot.agent.tools.base import Tool

from lib.arima import run_arima_stock
from lib.charts import generate_arima_chart, new_chart_filename
from lib.constants import ARIMA_ORDER, DEFAULT_FORECAST_DAYS


class ArimaStockTool(Tool):
    @property
    def name(self) -> str:
        return "arima_stock"

    @property
    def description(self) -> str:
        return (
            "使用 ARIMA(5,1,5) 预测指定股票未来 N 个交易日收盘价；"
            "从本地 MySQL 读取近一年历史收盘价建模"
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "ts_code": {
                    "type": "string",
                    "description": "股票 TS 代码，如 600519.SH（必填）",
                },
                "n": {
                    "type": "integer",
                    "description": f"预测未来交易日天数，默认 {DEFAULT_FORECAST_DAYS}",
                },
            },
            "required": ["ts_code"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, ts_code: str = "", n: int | None = None, **kwargs: Any) -> str:
        ts_code = (ts_code or "").strip()
        if not ts_code:
            return "Error: ts_code 为必填参数"

        forecast_days = int(n) if n is not None else DEFAULT_FORECAST_DAYS

        def _run() -> str:
            hist_df, forecast_df, parts = run_arima_stock(ts_code, forecast_days)
            stock_name = hist_df["name"].iloc[0]
            save_path, img_rel = new_chart_filename(f"arima_{ts_code.replace('.', '_')}")
            generate_arima_chart(
                hist_df,
                forecast_df,
                f"{stock_name} ARIMA{ARIMA_ORDER} 预测",
                save_path,
            )
            return "\n\n".join(parts) + f"\n\n![ARIMA预测图]({img_rel})"

        try:
            return await asyncio.to_thread(_run)
        except Exception as e:
            return f"Error: {e}"
