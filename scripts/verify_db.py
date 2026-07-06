#!/usr/bin/env python
# coding: utf-8
"""验证 customer.db：表结构、数据量、并跑一条 system_prompt 中的示例 SQL。"""
import os
import sqlite3

# Project Root 锚点：scripts/ 在一层子目录下，向上取一层即项目根
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
DB_PATH = os.path.join(DATA_DIR, 'customer.db')

conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()

print("=== 表结构 ===")
cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
tables = cur.fetchall()
for t in tables:
    print(f"表: {t[0]}")
    cur.execute(f"PRAGMA table_info({t[0]})")
    for col in cur.fetchall():
        print(f"  {col[1]:35s} {col[2]:10s}")
    print()

print("=== 数据量 ===")
cur.execute("SELECT COUNT(*) FROM customer_data")
print(f"customer_data: {cur.fetchone()[0]} 行")

print("\n=== 前3行客户数据 ===")
cur.execute("""SELECT customer_id, gender, age, occupation, city_level,
       total_aum, deposit_balance, customer_tier FROM customer_data LIMIT 3""")
for row in cur.fetchall():
    print(row)

print("\n=== 按客户等级统计（system_prompt 示例 SQL）===")
cur.execute("""
SELECT customer_tier, COUNT(*) AS customer_count,
       AVG(total_aum) AS avg_aum, SUM(total_aum) AS total_aum
FROM customer_data GROUP BY customer_tier
""")
for row in cur.fetchall():
    print(row)

print("\n=== 按年龄段统计客户数量（system_prompt 示例 SQL，去掉 MySQL 专有 FIELD 函数）===")
cur.execute("""
SELECT
    CASE
        WHEN age < 30 THEN '30岁以下'
        WHEN age BETWEEN 30 AND 45 THEN '30-45岁'
        WHEN age BETWEEN 46 AND 60 THEN '46-60岁'
        ELSE '60岁以上'
    END AS age_group,
    COUNT(*) AS customer_count
FROM customer_data
GROUP BY age_group
""")
for row in cur.fetchall():
    print(row)

print("\n=== 产品持有情况统计（system_prompt 示例 SQL）===")
cur.execute("""
SELECT
    COUNT(CASE WHEN deposit_balance > 0 THEN 1 END) AS deposit_customers,
    COUNT(CASE WHEN wealth_management_balance > 0 THEN 1 END) AS wealth_management_customers,
    COUNT(CASE WHEN fund_balance > 0 THEN 1 END) AS fund_customers,
    COUNT(CASE WHEN insurance_balance > 0 THEN 1 END) AS insurance_customers
FROM customer_data
""")
print(cur.fetchone())

conn.close()
