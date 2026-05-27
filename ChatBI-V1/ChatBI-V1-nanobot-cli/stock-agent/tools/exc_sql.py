import asyncio
from typing import Any

from nanobot.agent.tools.base import Tool

from lib.charts import generate_chart_png, new_chart_filename
from lib.sql_utils import run_exc_sql


class ExcSQLTool(Tool):
    @property
    def name(self) -> str:
        return "exc_sql"

    @property
    def description(self) -> str:
        return (
            "对 stock_prices 表执行 SQL 查询；多行结果返回表格并自动可视化，"
            "仅一行时只返回表格"
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "sql_input": {
                    "type": "string",
                    "description": "要执行的 SQL 语句",
                }
            },
            "required": ["sql_input"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, sql_input: str = "", **kwargs: Any) -> str:
        if not sql_input.strip():
            return "Error: sql_input 不能为空"

        def _run() -> str:
            df, md = run_exc_sql(sql_input)
            if len(df) == 1:
                return md
            save_path, img_rel = new_chart_filename("stock")
            generate_chart_png(df, save_path)
            return f"{md}\n\n![行情图]({img_rel})"

        return await asyncio.to_thread(_run)
