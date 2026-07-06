#!/usr/bin/env python
# coding: utf-8

import pandas as pd
from openai import OpenAI
import time
import os

# 加载 .env 文件
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env'))
except ImportError:
    pass

# Project Root 锚点：pipeline/ 在一层子目录下，向上取一层即项目根
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')

# 从环境变量读取 LLM 配置（OpenAI 兼容接口）
client = OpenAI(
    api_key=os.getenv('LLM_API_KEY', ''),
    base_url=os.getenv('LLM_BASE_URL', 'https://api.supxh.xin/v1')
)
LLM_MODEL = os.getenv('LLM_MODEL', 'deepseek-v4-pro')

# 封装模型调用
def get_explanation(prompt):
    messages = [
        {"role": "system", "content": "你是一名银行客户资产分析师，请根据输入内容，简明扼要地用中文解释影响客户未来3个月资产是否能达到100万的最重要因素。"},
        {"role": "user", "content": prompt}
    ]
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"解释生成失败: {e}"

# 读取客户数据
file_path = os.path.join(OUTPUT_DIR, 'simulated_customers.xlsx')
df = pd.read_excel(file_path)

# 需要分析的特征
features = [
    'total_assets', 'monthly_income', 'product_count', 'app_login_count',
    'financial_repurchase_count', 'investment_monthly_count'
]

# 为每个客户生成解释
explanations = []
for idx, row in df.iterrows():
    pred = row['预测结果']
    print('pred:', pred)
    shap_cols = [f'SHAP_{f}' for f in features]
    shap_vals = row[shap_cols].values
    # 找到绝对值最大的特征
    max_idx = abs(shap_vals).argmax()
    key_feat = features[max_idx]
    shap_val = shap_vals[max_idx]
    # 构造prompt
    prompt = f"客户特征：{', '.join([f'{f}={row[f]}' for f in features])}\n预测结果：{pred}\n最重要特征：{key_feat} (SHAP值={shap_val:.2f})。请用一句话解释该客户为何{pred}。"
    explanation = get_explanation(prompt)
    explanations.append(explanation)
    time.sleep(0.5)  # 防止QPS超限

df['客户解释'] = explanations
out_path = os.path.join(OUTPUT_DIR, 'simulated_customers_with_explain.xlsx')
df.to_excel(out_path, index=False)
print(f'已生成带客户解释的Excel：{out_path}')

# 中文注释：
# 本脚本自动为每个客户生成资产预测解释，调用DeepSeek-V4-Pro，写入新Excel。
