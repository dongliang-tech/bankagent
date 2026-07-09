# QuantMind — 量化智脑 · 金融决策助手

> **QuantMind** is an AI-powered Quantitative Intelligence Brain for financial decision-making.
> Built with LightGBM + SHAP + ARIMA + Flask + SQLite + qwen-agent.

> 一个面向**金融投资与银行风控**的 **量化智脑·金融决策助手** 项目。基于 LLM Agent 与机器学习算法，通过自然语言交互即可分析客户数据、预测资产趋势、挖掘投资模式，覆盖数据建库、客户分层、分类预测、聚类分群、关联规则挖掘、AUM 时序预测、Web 看板、AI 智能助手等全链路能力。

---

## 效果展示

### AI 智能助手 — 自然语言查询客户数据
![AI 智能助手](screenshots/assistant-chat.png)

### 客户经营可视化大屏
![可视化大屏](screenshots/dashboard-overview.png)

---

## 项目背景

**QuantMind（量化智脑）** 是一个金融量化分析与智能决策平台。通过整合客户基础信息、资产、行为等多维度数据，利用数据分析和智能算法，提升客户价值挖掘、精准营销和风险管理能力。

**核心功能场景：**

1. **量化预测** — 使用逻辑回归、决策树、LightGBM 等算法预测客户资产提升概率
2. **客户分群** — K-Means 聚类分析，精准定位高复购/家庭/年轻客群
3. **关联挖掘** — Apriori 算法挖掘存款、理财、基金、保险的产品组合模式
4. **趋势预测** — ARIMA 时序模型预测客户 AUM 增长趋势
5. **智能决策** — SHAP 可解释 AI，让每个预测都有据可循
6. **Web 看板** — 动态展示客户结构、资产分布等核心金融指标
7. **AI 助手** — 自然语言直接查数据库，自动生成 SQL + 可视化图表

---

## 项目结构

```
QuantMind — 量化智脑·金融决策助手/
├── data/                      # 数据资产 & SQLite 数据库
│   ├── customer_base.csv                  # 10,000 条客户基础信息
│   ├── customer_behavior_assets.csv       # 120,000 条月度行为资产记录
│   ├── create_sql.sql                     # MySQL 建表 DDL（参考）
│   ├── 客户数据库建表.sql                  # 单表 DDL（参考）
│   └── customer.db                        # 构建后生成的 SQLite 数据库
│
├── scripts/                   # 数据处理辅助脚本
│   ├── build_sqlite.py                  # 构建 SQLite 数据库
│   ├── verify_db.py                     # 验证数据库结构
│   └── read_data.py                     # CSV 数据预览
│
├── models/                    # 量化模型训练 & 预测
│   ├── logistic_regression_high_value.py      # 逻辑回归基线模型
│   ├── decision_tree_high_value.py            # 决策树模型
│   ├── lightgbm_high_value.py                 # LightGBM 主模型
│   ├── lightgbm_high_value_predict.py         # 单客户预测
│   ├── shap_lightgbm_high_value.py            # SHAP 可解释性分析
│   ├── clustering_customer_segmentation.py    # K-Means 聚类分群
│   ├── apriori_product_combination.py         # Apriori 关联规则挖掘
│   └── arima_asset_trend.py                  # ARIMA 时序预测
│
├── dashboard/                 # 金融决策 Web 看板
│   ├── app.py                           # Flask 后端服务
│   ├── templates/dashboard.html          # ECharts 可视化页面
│   └── static/echarts.min.js
│
├── assistant/                 # AI 金融决策助手
│   ├── bank_customer_assistant.py        # LLM Agent 智能助手
│   └── 智能助手问题集.md
│
├── pipeline/                  # 批量预测 & 营销决策链
│   ├── simulate_customers_and_predict.py  # 模拟客户 + 批量预测
│   ├── simulated_customers_explain.py     # LLM 个性化解释
│   └── 客户话术生成.py                     # 生成营销话术
│
├── experiments/               # 实验性探索
│   └── 1-情感分析-Qwen.py               # 通义千问情感分析 Demo
│
├── docs/                      # 量化模型解释文档
│   ├── 逻辑回归解释.md / 决策树解释.md
│   ├── LightGBM解释.md / LightGBM-SHAP解释.md
│   ├── 数据表字段含义.md
│   ├── 课题说明.md
│   └── 项目说明.txt
│
├── outputs/                   # 模型产出物（训练后生成）
│   ├── *.png                            # 可视化图片
│   ├── *.csv / *.xlsx                   # 数据输出
│   └── lgbm_high_value_model.txt        # LightGBM 模型文件
│
├── BreadBasket/               # Apriori 入门案例（面包店数据）
│   ├── BreadBasket_DMS.csv
│   └── apriori_breadbasket.py
│
├── screenshots/               # 效果截图
├── .gitignore / LICENSE / README.md / requirements.txt
```

---

## 快速开始

### 1. 环境准备
```bash
pip install -r requirements.txt
```

### 2. 数据库说明
SQLite 数据库 `data/customer.db` 已在仓库中（约 3.4 MB），开箱即用，无需手动构建。

> 如需从 CSV 重新构建，可运行：
> ```bash
> python scripts/build_sqlite.py   # 从 CSV 构建 SQLite 数据库
> python scripts/verify_db.py      # 验证数据库结构
> ```

### 3. 训练模型
```bash
python models/logistic_regression_high_value.py   # ① 逻辑回归
python models/decision_tree_high_value.py         # ② 决策树
python models/lightgbm_high_value.py              # ③ LightGBM
python models/shap_lightgbm_high_value.py         # ④ SHAP 解释
python models/clustering_customer_segmentation.py # ⑤ 聚类
python models/apriori_product_combination.py      # ⑥ 关联规则
python models/arima_asset_trend.py                # ⑦ 时序预测
```

### 4. Web 看板
```bash
python dashboard/app.py
# 访问 http://127.0.0.1:5001
```

### 5. AI 智能助手
支持任何 OpenAI 兼容的 LLM 接口：
```bash
export LLM_API_KEY="你的 API Key"
export LLM_BASE_URL="你的 API 地址/v1"
export LLM_MODEL="你的模型名"

python assistant/bank_customer_assistant.py
```

---

## 数据说明

| 文件 | 行数 | 说明 |
|------|------|------|
| customer_base.csv | 10,000 | 客户基础信息（年龄、职业、月收入、城市等级等） |
| customer_behavior_assets.csv | 120,000 | 月度行为资产记录 |

数据为**模拟生成**，不包含真实客户信息。

---

## 技术栈

Python 3.8+ · pandas · numpy · scikit-learn · LightGBM · SHAP · statsmodels · mlxtend · matplotlib · Flask · ECharts · qwen-agent

---

## 许可证

[MIT License](LICENSE)
