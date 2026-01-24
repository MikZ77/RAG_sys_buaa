#!/usr/bin/env python3
"""
测试自定义API连接，验证base_url配置是否正确
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

try:
    from core import config
    from openai import OpenAI
    
    print("=" * 60)
    print("API连接测试")
    print("=" * 60)
    print(f"LLM_PROVIDER: {config.LLM_PROVIDER}")
    print(f"CUSTOM_LLM_API_BASE: {config.CUSTOM_LLM_API_BASE}")
    print(f"CUSTOM_LLM_API_KEY: {'已设置' if config.CUSTOM_LLM_API_KEY else '未设置'}")
    print()
    
    # 初始化客户端
    base_url = config.CUSTOM_LLM_API_BASE.rstrip("/")
    print(f"使用base_url: {base_url}")
    
    client = OpenAI(
        api_key=config.CUSTOM_LLM_API_KEY,
        base_url=base_url
    )
    
    print(f"客户端base_url: {client.base_url}")
    print()
    
    # 测试API调用
    print("测试API调用...")
    try:
        response = client.chat.completions.create(
            model=config.CUSTOM_QA_MODEL,
            messages=[
                {"role": "user", "content": "你好，请回复'测试成功'"}
            ],
            max_tokens=50
        )
        print("✓ API调用成功！")
        print(f"响应: {response.choices[0].message.content}")
    except Exception as e:
        print(f"❌ API调用失败: {e}")
        print(f"错误类型: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        
        # 检查是否是URL问题
        if "404" in str(e) or "Invalid URL" in str(e):
            print()
            print("可能的解决方案：")
            print("1. 检查base_url格式是否正确")
            print("2. 尝试升级OpenAI SDK: pip install --upgrade openai")
            print("3. 检查API服务是否正常运行")
    
    print()
    print("=" * 60)
    
except ImportError as e:
    print(f"❌ 导入失败: {e}")
    print("请确保在正确的conda环境中运行此脚本")
except Exception as e:
    print(f"❌ 错误: {e}")
    import traceback
    traceback.print_exc()
