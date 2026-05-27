---
name: boll-detection
description: "布林带 20 日 + 2σ 检测超买超卖"
---

# Bollinger Detection Skill

## When to Use
- 用户要检测异常点、超买、超卖
- 关键词：布林带、BOLL、上轨、下轨

## Workflow
1. 确认 `ts_code`（必填）
2. 可选 `start_date` / `end_date`（YYYYMMDD）；默认近一年
3. 调用 `boll_detection(ts_code="...", start_date="...", end_date="...")`
4. 汇总超买/超卖次数与关键日期，结合图表说明

## 判定规则
- 收盘价 > 上轨(MA20+2σ) → 超买
- 收盘价 < 下轨(MA20-2σ) → 超卖
