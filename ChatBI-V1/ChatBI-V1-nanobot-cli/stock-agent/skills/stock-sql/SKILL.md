---
name: stock-sql
description: "编写并执行 stock_prices 表的 SQL 查询"
---

# Stock SQL Skill

## When to Use
- 用户需要灵活查询、聚合、对比、排序行情数据
- 问题无法直接用 arima_stock / boll_detection 覆盖

## Workflow
1. 确认 ts_code、日期区间、指标字段
2. 编写 SQL（仅 SELECT）
3. 调用 `exc_sql(sql_input="...")`
4. 结合返回的表格、描述统计与图表回答用户

## SQL 要点
- `` `change` `` 必须加反引号；别名用 `price_change`
- 日期比较：`trade_date >= '20240101'`
- 双股对比时一次 SQL 查出全部数据，勿臆造缺失

## 输出
- 原样转发工具返回的 markdown 与图片
