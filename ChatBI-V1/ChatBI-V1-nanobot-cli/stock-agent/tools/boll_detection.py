import asyncio
from typing import Any

from nanobot.agent.tools.base import Tool

from lib.boll import run_boll_detection
from lib.charts import generate_boll_chart, new_chart_filename
from lib.constants import BOLL_SIGMA, BOLL_WINDOW


class BollDetectionTool(Tool):
    @property
    def name(self) -> str:
        return "boll_detection"

    @property
    def description(self) -> str:
        return (
            "布林带（20日+2σ）检测超买/超卖；"
            "从本地 MySQL 读取行情，默认近一年，可自定义日期"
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
                "start_date": {
                    "type": "string",
                    "description": "开始日期 YYYYMMDD，默认近一年",
                },
                "end_date": {
                    "type": "string",
                    "description": "结束日期 YYYYMMDD，默认今天",
                },
            },
            "required": ["ts_code"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(
        self,
        ts_code: str = "",
        start_date: str | None = None,
        end_date: str | None = None,
        **kwargs: Any,
    ) -> str:
        ts_code = (ts_code or "").strip()
        if not ts_code:
            return "Error: ts_code 为必填参数"

        def _run() -> str:
            boll_df, parts = run_boll_detection(ts_code, start_date, end_date)
            stock_name = boll_df["name"].iloc[0]
            save_path, img_rel = new_chart_filename(f"boll_{ts_code.replace('.', '_')}")
            generate_boll_chart(
                boll_df,
                f"{stock_name} 布林带{BOLL_WINDOW}日+{BOLL_SIGMA}σ",
                save_path,
            )
            return "\n\n".join(parts) + f"\n\n![布林带检测图]({img_rel})"

        try:
            return await asyncio.to_thread(_run)
        except Exception as e:
            return f"Error: {e}"
