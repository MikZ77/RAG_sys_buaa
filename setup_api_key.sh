#!/bin/bash
# API密钥配置脚本

# 检查.bashrc中是否已有API密钥配置
if grep -q "OPENAI_API_KEY\|ANTHROPIC_API_KEY" ~/.bashrc 2>/dev/null; then
    echo "检测到.bashrc中已存在API密钥配置"
    read -p "是否要更新API密钥? (y/n): " update
    if [ "$update" != "y" ]; then
        echo "取消配置"
        exit 0
    fi
fi

echo ""
echo "=========================================="
echo "RAG系统 API密钥配置"
echo "=========================================="
echo ""
echo "请选择要配置的API:"
echo "1. OpenAI API (GPT模型)"
echo "2. Anthropic API (Claude模型)"
echo "3. 两者都配置"
echo "4. 自定义OpenAI兼容API（例如 https://api.gpt.ge，用于 Gemini 模型）"
echo "5. 取消"
echo ""
read -p "请输入选项 (1-5): " choice

case $choice in
    1)
        read -p "请输入OpenAI API密钥 (sk-...): " openai_key
        if [ -n "$openai_key" ]; then
            # 移除旧的配置
            sed -i '/export OPENAI_API_KEY=/d' ~/.bashrc
            # 添加新配置
            echo "export OPENAI_API_KEY=\"$openai_key\"" >> ~/.bashrc
            export OPENAI_API_KEY="$openai_key"
            echo "✓ OpenAI API密钥已配置"
        fi
        ;;
    2)
        read -p "请输入Anthropic API密钥 (sk-ant-...): " anthropic_key
        if [ -n "$anthropic_key" ]; then
            # 移除旧的配置
            sed -i '/export ANTHROPIC_API_KEY=/d' ~/.bashrc
            # 添加新配置
            echo "export ANTHROPIC_API_KEY=\"$anthropic_key\"" >> ~/.bashrc
            export ANTHROPIC_API_KEY="$anthropic_key"
            echo "✓ Anthropic API密钥已配置"
        fi
        ;;
    3)
        read -p "请输入OpenAI API密钥 (sk-...): " openai_key
        read -p "请输入Anthropic API密钥 (sk-ant-...): " anthropic_key
        
        if [ -n "$openai_key" ]; then
            sed -i '/export OPENAI_API_KEY=/d' ~/.bashrc
            echo "export OPENAI_API_KEY=\"$openai_key\"" >> ~/.bashrc
            export OPENAI_API_KEY="$openai_key"
            echo "✓ OpenAI API密钥已配置"
        fi
        
        if [ -n "$anthropic_key" ]; then
            sed -i '/export ANTHROPIC_API_KEY=/d' ~/.bashrc
            echo "export ANTHROPIC_API_KEY=\"$anthropic_key\"" >> ~/.bashrc
            export ANTHROPIC_API_KEY="$anthropic_key"
            echo "✓ Anthropic API密钥已配置"
        fi
        ;;
    4)
        echo ""
        echo "配置自定义 OpenAI 兼容API，例如 api.gpt.ge"
        read -p "请输入自定义API的密钥 (例如 sk-... 或其他令牌): " custom_key
        read -p "请输入自定义API的 Base URL (默认: https://api.gpt.ge/v1): " custom_base

        if [ -n "$custom_key" ]; then
            # 移除旧的配置
            sed -i '/export CUSTOM_LLM_API_KEY=/d' ~/.bashrc
            echo "export CUSTOM_LLM_API_KEY=\"$custom_key\"" >> ~/.bashrc
            export CUSTOM_LLM_API_KEY="$custom_key"
            echo "✓ 自定义API密钥已配置 (CUSTOM_LLM_API_KEY)"
        fi

        if [ -n "$custom_base" ]; then
            sed -i '/export CUSTOM_LLM_API_BASE=/d' ~/.bashrc
            echo "export CUSTOM_LLM_API_BASE=\"$custom_base\"" >> ~/.bashrc
            export CUSTOM_LLM_API_BASE="$custom_base"
            echo "✓ 自定义API Base URL已配置 (CUSTOM_LLM_API_BASE)"
        else
            # 未输入则使用默认 https://api.gpt.ge/v1
            sed -i '/export CUSTOM_LLM_API_BASE=/d' ~/.bashrc
            echo "export CUSTOM_LLM_API_BASE=\"https://api.gpt.ge/v1\"" >> ~/.bashrc
            export CUSTOM_LLM_API_BASE="https://api.gpt.ge/v1"
            echo "✓ 已使用默认自定义API Base URL: https://api.gpt.ge/v1"
        fi
        ;;
    5)
        echo "取消配置"
        exit 0
        ;;
    *)
        echo "无效选项"
        exit 1
        ;;
esac

echo ""
echo "配置完成！"
echo ""
echo "注意：新的配置需要在新的shell会话中生效，或者运行以下命令："
echo "  source ~/.bashrc"
echo ""
echo "当前shell中已设置环境变量，可以立即使用。"

