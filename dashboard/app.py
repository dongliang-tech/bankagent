import os
import sqlite3
import pandas as pd
from flask import Flask, render_template, jsonify

# Project Root 锚点：dashboard/ 在一层子目录下，向上取一层即项目根
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(PROJECT_ROOT, 'data', 'customer.db')

app = Flask(__name__)


def get_conn():
    """获取 SQLite 数据库连接"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def read_data():
    """从 customer_data 表读取数据（10000 行，已去重宽表）"""
    conn = get_conn()
    try:
        df = pd.read_sql('SELECT * FROM customer_data', conn)
    finally:
        conn.close()
    return df


@app.route('/')
def index():
    return render_template('dashboard.html')


@app.route('/api/indicators')
def api_indicators():
    """核心指标卡片数据接口"""
    conn = get_conn()
    cur = conn.cursor()
    try:
        # 客户总数
        cur.execute('SELECT COUNT(*) FROM customer_data')
        total_customers = cur.fetchone()[0]

        # 总资产 / 平均资产
        cur.execute('SELECT SUM(total_aum), AVG(total_aum) FROM customer_data')
        row = cur.fetchone()
        total_assets = row[0] or 0
        avg_assets = row[1] or 0

        # 活跃客户：有手机银行登录行为的客户
        cur.execute("SELECT COUNT(*) FROM customer_data WHERE mobile_bank_login_count > 0")
        active_customers = cur.fetchone()[0]

        # 复购率：登录次数高于平均值的客户占比
        cur.execute('SELECT AVG(mobile_bank_login_count) FROM customer_data')
        avg_login = cur.fetchone()[0]
        if avg_login:
            cur.execute(
                'SELECT COUNT(*) FROM customer_data WHERE mobile_bank_login_count > ?',
                (avg_login,)
            )
            high_login = cur.fetchone()[0]
            repurchase_rate = high_login / total_customers
        else:
            repurchase_rate = 0
    finally:
        conn.close()

    return jsonify({
        'total_customers': int(total_customers),
        'total_assets': float(total_assets),
        'avg_assets': float(avg_assets),
        'active_customers': int(active_customers),
        'repurchase_rate': float(repurchase_rate)
    })


@app.route('/api/lifecycle')
def api_lifecycle():
    """客户生命周期分布（按客户等级）"""
    conn = get_conn()
    try:
        df = pd.read_sql("SELECT customer_tier FROM customer_data", conn)
        data = df['customer_tier'].value_counts().to_dict()
    finally:
        conn.close()
    # 处理 int64 → Python int
    return jsonify({k: int(v) for k, v in data.items()})


@app.route('/api/asset_level')
def api_asset_level():
    """客户资产等级分布"""
    conn = get_conn()
    try:
        df = pd.read_sql("SELECT total_aum FROM customer_data", conn)
        df['asset_level'] = pd.cut(
            df['total_aum'],
            bins=[0, 100000, 500000, 1000000, float('inf')],
            labels=['低资产', '中等资产', '高资产', '超高资产']
        )
        data = df['asset_level'].value_counts().to_dict()
    finally:
        conn.close()
    return jsonify({k: int(v) for k, v in data.items()})


@app.route('/api/product_holdings')
def api_product_holdings():
    """产品持有情况统计"""
    conn = get_conn()
    try:
        df = pd.read_sql(
            "SELECT deposit_balance, wealth_management_balance, fund_balance, insurance_balance FROM customer_data",
            conn
        )
        result = {
            'deposit_flag': int((df['deposit_balance'] > 0).sum()),
            'financial_flag': int((df['wealth_management_balance'] > 0).sum()),
            'fund_flag': int((df['fund_balance'] > 0).sum()),
            'insurance_flag': int((df['insurance_balance'] > 0).sum()),
        }
    finally:
        conn.close()
    return jsonify(result)


@app.route('/api/app_active_trend')
def api_app_active_trend():
    """客户行为与活跃度（按登录次数分组统计）"""
    conn = get_conn()
    try:
        df = pd.read_sql("SELECT mobile_bank_login_count FROM customer_data", conn)
        df['login_group'] = pd.cut(
            df['mobile_bank_login_count'],
            bins=[0, 5, 10, 15, 20, float('inf')],
            labels=['0-5次', '6-10次', '11-15次', '16-20次', '20次以上']
        )
        trend = df['login_group'].value_counts().sort_index()
        data = {k: int(v) for k, v in trend.to_dict().items()}
    finally:
        conn.close()
    return jsonify(data)


@app.route('/api/risk')
def api_risk():
    """风险与预警分析（根据登录频率判断）"""
    conn = get_conn()
    cur = conn.cursor()
    try:
        cur.execute('SELECT AVG(mobile_bank_login_count) FROM customer_data')
        avg_count = cur.fetchone()[0]
        cur.execute('SELECT mobile_bank_login_count FROM customer_data')
        login_counts = [row[0] for row in cur.fetchall()]
        std_count = pd.Series(login_counts).std()

        data = {'高风险': 0, '中风险': 0, '低风险': 0}
        for val in login_counts:
            if pd.isnull(val) or val == 0:
                data['高风险'] += 1
            elif val < avg_count - 0.5 * std_count:
                data['中风险'] += 1
            else:
                data['低风险'] += 1
    finally:
        conn.close()
    return jsonify(data)


if __name__ == '__main__':
    app.run(debug=True, port=5001)
