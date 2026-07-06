#!/usr/bin/env python
# coding: utf-8
"""
基于 create_sql.sql + customer_base.csv + customer_behavior_assets.csv
在本地创建 SQLite 数据库 customer.db。

最终结构对齐 bank_customer_assistant.py 中 system_prompt 的 customer_data 宽表，
便于智能助手直接编写 SQL 查询。
"""

import os
import sqlite3
import pandas as pd
import numpy as np

# Project Root 锚点：scripts/ 在一层子目录下，向上取一层即项目根
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
DB_PATH = os.path.join(DATA_DIR, 'customer.db')
BASE_CSV = os.path.join(DATA_DIR, 'customer_base.csv')
BEHAVIOR_CSV = os.path.join(DATA_DIR, 'customer_behavior_assets.csv')


def get_connection():
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    return sqlite3.connect(DB_PATH)


def create_tables(conn):
    """按 system_prompt 中的 customer_data 宽表结构建表（SQLite 兼容写法）"""
    cur = conn.cursor()

    cur.execute('''
        CREATE TABLE IF NOT EXISTS customer_data (
            customer_id                              TEXT PRIMARY KEY,
            gender                                   TEXT,
            age                                      INTEGER,
            occupation                               TEXT,
            marital_status                           TEXT,
            city_level                               TEXT,
            account_open_date                        TEXT,
            total_aum                                REAL,
            deposit_balance                          REAL,
            wealth_management_balance                REAL,
            fund_balance                             REAL,
            insurance_balance                        REAL,
            monthly_transaction_count                REAL,
            monthly_transaction_amount               REAL,
            last_transaction_date                    TEXT,
            mobile_bank_login_count                  INTEGER,
            last_mobile_login                        TEXT,
            customer_tier                            TEXT
        )
    ''')

    cur.execute('CREATE INDEX IF NOT EXISTS idx_customer_tier ON customer_data(customer_tier)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_age ON customer_data(age)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_total_aum ON customer_data(total_aum)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_occupation ON customer_data(occupation)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_city_level ON customer_data(city_level)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_account_open_date ON customer_data(account_open_date)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_last_transaction_date ON customer_data(last_transaction_date)')

    conn.commit()


def _map_gender(v):
    """把 '男'/'女' 映射成 'M'/'F'"""
    if v is None:
        return None
    v = str(v).strip()
    if v == '男':
        return 'M'
    if v == '女':
        return 'F'
    return v


def _map_tier(total_aum):
    """根据 total_aum 计算客户等级，与 system_prompt 中说明一致"""
    if pd.isna(total_aum):
        return None
    if total_aum < 500000:
        return '普通'
    if total_aum < 800000:
        return '潜力'
    if total_aum < 1000000:
        return '临界'
    return '高净值'


def build_customer_data():
    """合并 customer_base + customer_behavior_assets（取每个客户最新 stat_month）生成 customer_data 宽表"""
    try:
        df_base = pd.read_csv(BASE_CSV, encoding='utf-8')
    except UnicodeDecodeError:
        df_base = pd.read_csv(BASE_CSV, encoding='gbk')

    try:
        df_beh = pd.read_csv(BEHAVIOR_CSV, encoding='utf-8')
    except UnicodeDecodeError:
        df_beh = pd.read_csv(BEHAVIOR_CSV, encoding='gbk')

    # 取每个客户最新月份的行为记录
    df_beh = df_beh.sort_values(['customer_id', 'stat_month'])
    df_beh_latest = df_beh.groupby('customer_id', as_index=False).tail(1)

    df = pd.merge(df_base, df_beh_latest, on='customer_id', how='inner')

    # 字段映射 & 衍生
    out = pd.DataFrame()
    out['customer_id'] = df['customer_id']
    out['gender'] = df['gender'].map(_map_gender)
    out['age'] = df['age']
    out['occupation'] = df['occupation']
    out['marital_status'] = df['marriage_status']
    out['city_level'] = df['city_level']
    out['account_open_date'] = df['open_account_date']

    out['total_aum'] = df['total_assets']
    out['deposit_balance'] = df['deposit_balance']
    out['wealth_management_balance'] = df['financial_balance']
    out['fund_balance'] = df['fund_balance']
    out['insurance_balance'] = df['insurance_balance']

    # 交易行为映射
    out['monthly_transaction_count'] = df['investment_monthly_count']
    out['monthly_transaction_amount'] = df['credit_card_monthly_expense']
    # 最近交易日期用 stat_month 代表
    out['last_transaction_date'] = df['stat_month']

    # APP 行为映射
    out['mobile_bank_login_count'] = df['app_login_count']
    out['last_mobile_login'] = df['last_app_login_time']

    # 客户等级由 total_aum 衍生
    out['customer_tier'] = out['total_aum'].apply(_map_tier)

    return out


def import_customer_data(conn):
    df = build_customer_data()
    df.to_sql('customer_data', conn, if_exists='append', index=False)
    print(f'customer_data 导入完成：{len(df)} 行')


def main():
    print(f'数据库文件路径: {DB_PATH}')
    conn = get_connection()
    try:
        create_tables(conn)
        import_customer_data(conn)
        conn.commit()
        print('数据库创建与数据导入完成。')
    finally:
        conn.close()


if __name__ == '__main__':
    main()
