#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
股票投研智能问答机器人（assistant_stock_bot-3）自动化评测脚本。

功能：
  1. 加载标准评测数据集（JSON，50+ 条）
  2. 调用 assistant_stock_bot-3 的 init_agent_service + run_nonstream
  3. 统计工具路由准确率、关键词匹配度、实体命中率、SQL 结构匹配等
  4. 输出 JSON 明细 + Markdown 评测报告 + 错误案例文件

用法：
  python stock_bot_evaluator.py
  python stock_bot_evaluator.py --limit 5
  python stock_bot_evaluator.py --dataset eval/stock_eval_dataset.json
  python stock_bot_evaluator.py --ids sql_001,arima_001
  python stock_bot_evaluator.py --dry-run

环境变量：
  DASHSCOPE_API_KEY, MYSQL_*（与 assistant_stock_bot-3 相同）
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 路径与机器人模块加载（支持 assistant_stock_bot-3.py 文件名含连字符）
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "eval" / "stock_eval_dataset.json"
DEFAULT_REPORT_DIR = ROOT / "eval_reports"
BOT_MODULE_PATH = ROOT / "assistant_stock_bot-3.py"
_BOT_MOD_CACHE: Any = None


def load_stock_bot_module():
    """动态加载 assistant_stock_bot-3.py（单例缓存，避免重复注册工具）。"""
    global _BOT_MOD_CACHE
    if _BOT_MOD_CACHE is not None:
        return _BOT_MOD_CACHE
    if not BOT_MODULE_PATH.exists():
        raise FileNotFoundError(f"未找到机器人模块: {BOT_MODULE_PATH}")
    spec = importlib.util.spec_from_file_location("assistant_stock_bot_3", BOT_MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    _BOT_MOD_CACHE = mod
    return mod


# ---------------------------------------------------------------------------
# 工具调用追踪（评测时挂载到三个 register_tool 类上）
# ---------------------------------------------------------------------------

@dataclass
class ToolCallRecord:
    tool: str
    arguments: dict[str, Any]
    success: bool
    error: str | None = None
    result_preview: str = ""


def _patch_tools(tracer: "ToolCallTracer") -> None:
    bot_mod = load_stock_bot_module()
    mapping = {
        "ExcSQLTool": "exc_sql",
        "ArimaStockTool": "arima_stock",
        "BollDetectionTool": "boll_detection",
    }
    for cls_name, tool_name in mapping.items():
        cls = getattr(bot_mod, cls_name)
        original = cls.call

        def make_wrapper(name: str, orig):
            def wrapped(self, params: str, **kwargs):
                args: dict[str, Any] = {}
                try:
                    args = json.loads(params) if params else {}
                except json.JSONDecodeError:
                    args = {"raw": params}
                rec = ToolCallRecord(tool=name, arguments=args, success=True)
                try:
                    out = orig(self, params, **kwargs)
                    rec.result_preview = (out or "")[:800]
                    low = (out or "").lower()
                    if "error" in low[:80] or "exception" in low[:80]:
                        rec.success = False
                        rec.error = (out or "")[:300]
                    return out
                except Exception as e:
                    rec.success = False
                    rec.error = str(e)
                    raise
                finally:
                    tracer.calls.append(rec)

            return wrapped

        cls.call = make_wrapper(tool_name, original)
        tracer._patched.append((cls, "call", original))


class ToolCallTracer:
    """上下文内记录 exc_sql / arima_stock / boll_detection 的调用。"""

    def __init__(self) -> None:
        self.calls: list[ToolCallRecord] = []
        self._patched: list[tuple[Any, str, Any]] = []

    def __enter__(self) -> ToolCallTracer:
        _patch_tools(self)
        return self

    def __exit__(self, *args) -> None:
        for cls, attr, original in self._patched:
            setattr(cls, attr, original)
        self._patched.clear()


# ---------------------------------------------------------------------------
# 机器人调用
# ---------------------------------------------------------------------------

def _msg_get(msg: Any, key: str, default=None):
    if isinstance(msg, dict):
        return msg.get(key, default)
    return getattr(msg, key, default)


def _extract_text_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(item.get("text", "") or item.get("content", ""))
            else:
                parts.append(getattr(item, "text", "") or str(item))
        return "\n".join(p for p in parts if p)
    return str(content)


def run_bot_question(bot, question: str, tracer: ToolCallTracer) -> dict[str, Any]:
    """单次问答，返回解析后的结构化结果。"""
    t0 = time.perf_counter()
    error = None
    answer = ""
    assistant_tool_calls: list[str] = []

    try:
        with tracer:
            messages = [{"role": "user", "content": question}]
            responses = bot.run_nonstream(messages)
        elapsed = time.perf_counter() - t0

        texts: list[str] = []
        for msg in responses or []:
            role = _msg_get(msg, "role", "")
            if role == "assistant":
                fn = _msg_get(msg, "function_call")
                if fn:
                    name = _msg_get(fn, "name", "") if not isinstance(fn, dict) else fn.get("name", "")
                    if name:
                        assistant_tool_calls.append(name)
                content = _extract_text_content(_msg_get(msg, "content"))
                if content.strip():
                    texts.append(content.strip())

        answer = texts[-1] if texts else ""
        if not answer and tracer.calls:
            answer = tracer.calls[-1].result_preview

        return {
            "answer": answer,
            "latency_sec": round(elapsed, 2),
            "error": None,
            "tool_calls": [asdict(c) for c in tracer.calls],
            "tools_used": [c.tool for c in tracer.calls],
            "assistant_tool_calls": assistant_tool_calls,
            "tool_success": all(c.success for c in tracer.calls) if tracer.calls else True,
        }
    except Exception as e:
        return {
            "answer": answer,
            "latency_sec": round(time.perf_counter() - t0, 2),
            "error": f"{type(e).__name__}: {e}",
            "tool_calls": [asdict(c) for c in tracer.calls],
            "tools_used": [c.tool for c in tracer.calls],
            "assistant_tool_calls": assistant_tool_calls,
            "tool_success": False,
            "traceback": traceback.format_exc(),
        }


# ---------------------------------------------------------------------------
# 评分逻辑
# ---------------------------------------------------------------------------

@dataclass
class CaseScore:
    case_id: str
    question: str
    category: str
    passed: bool
    composite_score: float
    response_success: float
    tool_routing: float
    keyword_match: float
    entity_match: float
    sql_structure: float
    no_hallucination: float
    tool_execution: float
    latency_sec: float
    tools_used: list[str] = field(default_factory=list)
    failure_reasons: list[str] = field(default_factory=list)
    answer_preview: str = ""


def _keyword_recall(text: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    text_l = text.lower()
    hit = sum(1 for k in keywords if k.lower() in text_l)
    return hit / len(keywords)


def _entity_recall(text: str, entities: list[str], tool_calls: list[dict]) -> float:
    if not entities:
        return 1.0
    blob = text.lower()
    for tc in tool_calls:
        blob += json.dumps(tc.get("arguments", {}), ensure_ascii=False).lower()
        blob += (tc.get("result_preview") or "").lower()
    hit = sum(1 for e in entities if e.lower() in blob)
    return hit / len(entities)


def _sql_structure_score(tool_calls: list[dict], patterns: list[str]) -> float:
    if not patterns:
        return 1.0
    sql_blob = ""
    for tc in tool_calls:
        if tc.get("tool") == "exc_sql":
            sql_blob += json.dumps(tc.get("arguments", {}), ensure_ascii=False)
    if not sql_blob:
        return 0.0
    sql_l = sql_blob.lower()
    hit = sum(1 for p in patterns if p.lower() in sql_l)
    return hit / len(patterns)


def _tool_routing_score(case: dict, tools_used: list[str]) -> float:
    expected_one = case.get("expected_tool")
    expected_many = case.get("expected_tools")
    if expected_many:
        if not tools_used:
            return 0.0
        hit = sum(1 for t in expected_many if t in tools_used)
        return hit / len(expected_many)
    if expected_one:
        return 1.0 if expected_one in tools_used else 0.0
    return 1.0


def score_case(case: dict, run: dict[str, Any]) -> CaseScore:
    """对单条用例打分。"""
    answer = run.get("answer") or ""
    tool_calls = run.get("tool_calls") or []
    tools_used = run.get("tools_used") or []
    reasons: list[str] = []

    # 1. 响应成功
    response_success = 1.0 if (not run.get("error") and len(answer.strip()) >= 20) else 0.0
    if response_success < 1:
        reasons.append("响应失败或回答过短")

    # 2. 工具执行成功
    tool_execution = 1.0 if run.get("tool_success", True) else 0.0
    if tool_execution < 1:
        reasons.append("工具执行报错")

    # 3. 工具路由
    tool_routing = _tool_routing_score(case, tools_used)
    if tool_routing < 1:
        exp = case.get("expected_tool") or case.get("expected_tools")
        reasons.append(f"工具路由不符，期望 {exp}，实际 {tools_used}")

    # 4. 关键词匹配
    keyword_match = _keyword_recall(
        answer + " ".join(tc.get("result_preview", "") for tc in tool_calls),
        case.get("expected_keywords", []),
    )
    min_kw = case.get("min_keyword_ratio", 0.4)
    if keyword_match < min_kw:
        reasons.append(f"关键词匹配率 {keyword_match:.0%} < {min_kw:.0%}")

    # 5. 实体命中
    entity_match = _entity_recall(answer, case.get("expected_entities", []), tool_calls)
    if entity_match < 0.5 and case.get("expected_entities"):
        reasons.append(f"实体命中率 {entity_match:.0%}")

    # 6. SQL 结构（仅 exc_sql 类用例严格考核）
    sql_patterns = case.get("sql_should_contain", [])
    if sql_patterns and case.get("expected_tool") == "exc_sql":
        sql_structure = _sql_structure_score(tool_calls, sql_patterns)
        if sql_structure < 0.6:
            reasons.append(f"SQL 结构匹配 {sql_structure:.0%}")
    else:
        sql_structure = 1.0 if not sql_patterns else _sql_structure_score(tool_calls, sql_patterns)

    # 7. 幻觉禁忌词
    forbidden = case.get("forbidden_keywords", [])
    no_hallucination = 1.0
    for f in forbidden:
        if f in answer:
            no_hallucination = 0.0
            reasons.append(f"出现禁忌词: {f}")
            break

    # 加权综合分
    weights = {
        "response_success": 0.15,
        "tool_execution": 0.10,
        "tool_routing": 0.25,
        "keyword_match": 0.25,
        "entity_match": 0.10,
        "sql_structure": 0.10,
        "no_hallucination": 0.05,
    }
    composite = (
        response_success * weights["response_success"]
        + tool_execution * weights["tool_execution"]
        + tool_routing * weights["tool_routing"]
        + keyword_match * weights["keyword_match"]
        + entity_match * weights["entity_match"]
        + sql_structure * weights["sql_structure"]
        + no_hallucination * weights["no_hallucination"]
    )

    pass_threshold = case.get("pass_threshold", 0.65)
    passed = composite >= pass_threshold and response_success >= 1 and tool_execution >= 1

    return CaseScore(
        case_id=case["id"],
        question=case["question"],
        category=case.get("category", "unknown"),
        passed=passed,
        composite_score=round(composite, 4),
        response_success=response_success,
        tool_routing=round(tool_routing, 4),
        keyword_match=round(keyword_match, 4),
        entity_match=round(entity_match, 4),
        sql_structure=round(sql_structure, 4),
        no_hallucination=no_hallucination,
        tool_execution=tool_execution,
        latency_sec=run.get("latency_sec", 0),
        tools_used=tools_used,
        failure_reasons=reasons,
        answer_preview=answer[:400].replace("\n", " "),
    )


# ---------------------------------------------------------------------------
# 报告生成
# ---------------------------------------------------------------------------

def aggregate_scores(scores: list[CaseScore]) -> dict[str, Any]:
    n = len(scores) or 1
    passed = sum(1 for s in scores if s.passed)
    by_cat: dict[str, list[CaseScore]] = {}
    for s in scores:
        by_cat.setdefault(s.category, []).append(s)

    cat_stats = {}
    for cat, items in sorted(by_cat.items()):
        cat_stats[cat] = {
            "count": len(items),
            "pass_rate": round(sum(1 for i in items if i.passed) / len(items), 4),
            "avg_composite": round(sum(i.composite_score for i in items) / len(items), 4),
            "avg_tool_routing": round(sum(i.tool_routing for i in items) / len(items), 4),
            "avg_keyword_match": round(sum(i.keyword_match for i in items) / len(items), 4),
        }

    return {
        "total": len(scores),
        "passed": passed,
        "failed": len(scores) - passed,
        "pass_rate": round(passed / n, 4),
        "avg_composite_score": round(sum(s.composite_score for s in scores) / n, 4),
        "avg_tool_routing": round(sum(s.tool_routing for s in scores) / n, 4),
        "avg_keyword_match": round(sum(s.keyword_match for s in scores) / n, 4),
        "avg_entity_match": round(sum(s.entity_match for s in scores) / n, 4),
        "avg_sql_structure": round(sum(s.sql_structure for s in scores) / n, 4),
        "avg_latency_sec": round(sum(s.latency_sec for s in scores) / n, 2),
        "query_accuracy": round(sum(s.tool_routing * s.tool_execution for s in scores) / n, 4),
        "answer_match_score": round(sum(s.keyword_match for s in scores) / n, 4),
        "by_category": cat_stats,
    }


def write_markdown_report(
    summary: dict[str, Any],
    scores: list[CaseScore],
    errors: list[dict],
    report_path: Path,
) -> None:
    lines = [
        "# 股票投研机器人评测报告",
        "",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 评测模块：`assistant_stock_bot-3.py`",
        "",
        "## 核心指标",
        "",
        "| 指标 | 数值 |",
        "|------|------|",
        f"| 用例总数 | {summary['total']} |",
        f"| 通过数 | {summary['passed']} |",
        f"| 失败数 | {summary['failed']} |",
        f"| **通过率** | **{summary['pass_rate']:.1%}** |",
        f"| 综合得分（均值） | {summary['avg_composite_score']:.2%} |",
        f"| **查询准确率（工具路由×执行）** | **{summary['query_accuracy']:.1%}** |",
        f"| **回答匹配度（关键词）** | **{summary['answer_match_score']:.1%}** |",
        f"| 实体命中率（均值） | {summary['avg_entity_match']:.1%} |",
        f"| SQL 结构匹配（均值） | {summary['avg_sql_structure']:.1%} |",
        f"| 平均响应时延（秒） | {summary['avg_latency_sec']} |",
        "",
        "## 分类统计",
        "",
        "| 分类 | 用例数 | 通过率 | 综合分 | 工具路由 | 关键词匹配 |",
        "|------|--------|--------|--------|----------|------------|",
    ]
    for cat, st in summary["by_category"].items():
        lines.append(
            f"| {cat} | {st['count']} | {st['pass_rate']:.1%} | "
            f"{st['avg_composite']:.1%} | {st['avg_tool_routing']:.1%} | {st['avg_keyword_match']:.1%} |"
        )

    lines.extend(["", "## 失败用例摘要", ""])
    failed = [s for s in scores if not s.passed]
    if not failed:
        lines.append("无失败用例。")
    else:
        lines.append("| ID | 分类 | 综合分 | 失败原因 |")
        lines.append("|----|------|--------|----------|")
        for s in failed[:30]:
            reason = "; ".join(s.failure_reasons) or "综合分未达标"
            lines.append(f"| {s.case_id} | {s.category} | {s.composite_score:.2%} | {reason} |")
        if len(failed) > 30:
            lines.append(f"\n*另有 {len(failed) - 30} 条失败用例见 errors.jsonl*")

    lines.extend(["", "## 指标说明", ""])
    lines.extend([
        "- **查询准确率**：期望工具被正确调用且执行无报错（路由 × 执行）。",
        "- **回答匹配度**：回答与工具结果中期望关键词的召回率均值。",
        "- **综合得分**：响应成功、工具、关键词、实体、SQL 结构、禁忌词加权。",
        "- 默认通过阈值：综合分 ≥ 65%，且响应成功、工具无报错。",
    ])

    report_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def load_dataset(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data.get("cases", data)
    if not isinstance(cases, list) or len(cases) < 50:
        print(f"[警告] 数据集仅 {len(cases)} 条，建议 50 条以上")
    return cases


def validate_dataset(cases: list[dict]) -> None:
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("数据集存在重复 id")
    for c in cases:
        if "question" not in c or "id" not in c:
            raise ValueError(f"用例缺少 id/question: {c}")


def run_evaluation(args: argparse.Namespace) -> int:
    dataset_path = Path(args.dataset)
    cases = load_dataset(dataset_path)
    validate_dataset(cases)

    if args.ids:
        id_set = {x.strip() for x in args.ids.split(",")}
        cases = [c for c in cases if c["id"] in id_set]

    if args.limit:
        cases = cases[: args.limit]

    print(f"加载评测集: {dataset_path}，共 {len(cases)} 条")
    if args.dry_run:
        print("[dry-run] 数据集校验通过，未调用机器人。")
        return 0

    bot_mod = load_stock_bot_module()
    print("初始化股票助手...")
    bot = bot_mod.init_agent_service()

    scores: list[CaseScore] = []
    error_details: list[dict] = []

    for idx, case in enumerate(cases, 1):
        print(f"\n[{idx}/{len(cases)}] {case['id']}: {case['question'][:50]}...")
        tracer = ToolCallTracer()
        run = run_bot_question(bot, case["question"], tracer)
        sc = score_case(case, run)
        scores.append(sc)

        record = {
            "case": case,
            "run": run,
            "score": asdict(sc),
        }
        if not sc.passed or run.get("error"):
            error_details.append(record)
        status = "PASS" if sc.passed else "FAIL"
        print(
            f"  => {status} 综合={sc.composite_score:.0%} "
            f"工具={sc.tool_routing:.0%} 关键词={sc.keyword_match:.0%} "
            f"耗时={sc.latency_sec}s"
        )

    summary = aggregate_scores(scores)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / f"eval_results_{ts}.json"
    md_path = out_dir / f"eval_report_{ts}.md"
    err_path = out_dir / f"eval_errors_{ts}.jsonl"

    payload = {"summary": summary, "scores": [asdict(s) for s in scores], "errors": error_details}
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(summary, scores, error_details, md_path)

    with err_path.open("w", encoding="utf-8") as f:
        for item in error_details:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("\n" + "=" * 60)
    print(f"评测完成: 通过率 {summary['pass_rate']:.1%} ({summary['passed']}/{summary['total']})")
    print(f"查询准确率: {summary['query_accuracy']:.1%}")
    print(f"回答匹配度: {summary['answer_match_score']:.1%}")
    print(f"报告: {md_path}")
    print(f"明细: {json_path}")
    print(f"错误案例: {err_path}")
    return 0 if summary["failed"] == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="股票投研机器人自动化评测")
    p.add_argument("--dataset", default=str(DEFAULT_DATASET), help="评测数据集 JSON 路径")
    p.add_argument("--output", default=str(DEFAULT_REPORT_DIR), help="报告输出目录")
    p.add_argument("--limit", type=int, default=None, help="仅跑前 N 条（调试用）")
    p.add_argument("--ids", default=None, help="仅跑指定 id，逗号分隔")
    p.add_argument("--dry-run", action="store_true", help="仅校验数据集")
    return p


if __name__ == "__main__":
    parser = build_parser()
    ns = parser.parse_args()
    try:
        sys.exit(run_evaluation(ns))
    except KeyboardInterrupt:
        print("\n评测已中断")
        sys.exit(130)
