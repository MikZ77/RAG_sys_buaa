#!/usr/bin/env python3
"""
API密钥配置脚本
"""
import os
import sys

def configure_api_key():
    """配置API密钥到.bashrc"""
    bashrc_path = os.path.expanduser("~/.bashrc")
    
    print("=" * 50)
    print("RAG系统 API密钥配置")
    print("=" * 50)
    print()
    print("请选择要配置的API:")
    print("1. OpenAI API (GPT模型)")
    print("2. Anthropic API (Claude模型)")
    print("3. 两者都配置")
    print("4. 取消")
    print()
    
    choice = input("请输入选项 (1-4): ").strip()
    
    # 读取现有的.bashrc内容
    if os.path.exists(bashrc_path):
        with open(bashrc_path, 'r') as f:
            bashrc_content = f.read()
    else:
        bashrc_content = ""
    
    # 移除旧的API密钥配置
    lines = bashrc_content.split('\n')
    new_lines = []
    for line in lines:
        if not line.strip().startswith('export OPENAI_API_KEY=') and \
           not line.strip().startswith('export ANTHROPIC_API_KEY='):
            new_lines.append(line)
    
    bashrc_content = '\n'.join(new_lines)
    
    # 添加新的配置
    config_added = False
    if choice == '1':
        api_key = input("请输入OpenAI API密钥 (sk-...): ").strip()
        if api_key:
            bashrc_content += f'\n# RAG系统 API配置\nexport OPENAI_API_KEY="{api_key}"\n'
            os.environ['OPENAI_API_KEY'] = api_key
            config_added = True
            print("\n✓ OpenAI API密钥已配置")
    
    elif choice == '2':
        api_key = input("请输入Anthropic API密钥 (sk-ant-...): ").strip()
        if api_key:
            bashrc_content += f'\n# RAG系统 API配置\nexport ANTHROPIC_API_KEY="{api_key}"\n'
            os.environ['ANTHROPIC_API_KEY'] = api_key
            config_added = True
            print("\n✓ Anthropic API密钥已配置")
    
    elif choice == '3':
        openai_key = input("请输入OpenAI API密钥 (sk-...): ").strip()
        anthropic_key = input("请输入Anthropic API密钥 (sk-ant-...): ").strip()
        
        config_line = '\n# RAG系统 API配置\n'
        if openai_key:
            config_line += f'export OPENAI_API_KEY="{openai_key}"\n'
            os.environ['OPENAI_API_KEY'] = openai_key
            print("\n✓ OpenAI API密钥已配置")
        if anthropic_key:
            config_line += f'export ANTHROPIC_API_KEY="{anthropic_key}"\n'
            os.environ['ANTHROPIC_API_KEY'] = anthropic_key
            print("\n✓ Anthropic API密钥已配置")
        
        if openai_key or anthropic_key:
            bashrc_content += config_line
            config_added = True
    
    elif choice == '4':
        print("\n取消配置")
        return
    else:
        print("\n无效选项")
        return
    
    if config_added:
        # 保存到.bashrc
        with open(bashrc_path, 'w') as f:
            f.write(bashrc_content)
        
        print("\n" + "=" * 50)
        print("配置完成！")
        print("=" * 50)
        print("\n配置已保存到 ~/.bashrc")
        print("\n注意：新的配置需要在新的shell会话中生效，或者运行：")
        print("  source ~/.bashrc")
        print("\n当前Python会话中已设置环境变量，可以立即使用。")
        print()

if __name__ == "__main__":
    configure_api_key()

