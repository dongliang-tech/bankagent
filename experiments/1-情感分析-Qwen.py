#!/usr/bin/env python
# coding: utf-8

from openai import OpenAI
import os

# 加载 .env 文件
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env'))
except ImportError:
    pass

# 从环境变量读取 LLM 配置（OpenAI 兼容接口）
client = OpenAI(
    api_key=os.getenv('LLM_API_KEY', ''),
    base_url=os.getenv('LLM_BASE_URL', 'https://api.supxh.xin/v1')
)
LLM_MODEL = os.getenv('LLM_MODEL', 'deepseek-v4-pro')

def get_response(messages):
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages
    )
    return response

review = '这款音效特别好 给你意想不到的音质。'
messages=[
    {"role": "system", "content": "你是一名舆情分析师，帮我判断产品口碑的正负向，回复请用一个词语：正向 或者 负向"},
    {"role": "user", "content": review}
  ]

response = get_response(messages)
print(response.choices[0].message.content)
