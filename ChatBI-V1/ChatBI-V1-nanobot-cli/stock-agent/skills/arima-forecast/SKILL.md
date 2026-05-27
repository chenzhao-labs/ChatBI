---
name: arima-forecast
description: "使用 ARIMA(5,1,5) 预测股票未来收盘价"
---

# ARIMA Forecast Skill

## When to Use
- 用户要求预测未来 N 天/交易日股价
- 关键词：预测、ARIMA、未来走势

## Workflow
1. 确认 `ts_code`（必填）与预测天数 `n`（默认 5，最大 60）
2. 调用 `arima_stock(ts_code="600519.SH", n=5)`
3. 解读预测表与趋势图，并给出免责声明

## 说明
- 训练数据：截止今天近一年收盘价（MySQL）
- 模型：ARIMA(5,1,5)
- 预测日期为工作日近似，非严格 A 股日历
