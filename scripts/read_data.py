import os
import pandas as pd

# Project Root 锚点：scripts/ 在一层子目录下，向上取一层即项目根
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')

# 读取 customer_base.csv 的前5行
try:
    df_base = pd.read_csv(os.path.join(DATA_DIR, 'customer_base.csv'), encoding='utf-8')
except UnicodeDecodeError:
    df_base = pd.read_csv(os.path.join(DATA_DIR, 'customer_base.csv'), encoding='gbk')
print("customer_base.csv 前5行：")
print(df_base.head(5))
print("\n")

# 读取 customer_behavior_assets.csv 的前5行
try:
    df_assets = pd.read_csv(os.path.join(DATA_DIR, 'customer_behavior_assets.csv'), encoding='utf-8')
except UnicodeDecodeError:
    df_assets = pd.read_csv(os.path.join(DATA_DIR, 'customer_behavior_assets.csv'), encoding='gbk')
print("customer_behavior_assets.csv 前5行：")
print(df_assets.head(5))