#!/bin/bash

echo "=========================================="
echo "RAG系统快速启动脚本"
echo "=========================================="
echo ""

# 检查Python版本
python_version=$(python3 --version)
echo "Python版本: $python_version"
echo ""

# 检查是否已安装依赖
echo "检查依赖..."
if ! python3 -c "import torch" 2>/dev/null; then
    echo "正在安装依赖..."
    pip3 install -r requirements.txt
else
    echo "依赖已安装"
fi
echo ""

# 显示菜单
echo "请选择操作："
echo "1. 运行示例程序"
echo "2. 索引文档"
echo "3. 交互式问答"
echo "4. 查看配置"
echo "5. 退出"
echo ""

read -p "请输入选项 (1-5): " choice

case $choice in
    1)
        echo "运行示例程序..."
        python3 example.py
        ;;
    2)
        read -p "请输入文档文件路径: " data_file
        if [ -f "$data_file" ]; then
            python3 main.py --mode index --data "$data_file"
        else
            echo "错误: 文件不存在"
        fi
        ;;
    3)
        echo "启动交互式问答..."
        echo "输入 'quit' 退出"
        python3 main.py
        ;;
    4)
        echo "当前配置："
        cat config.py
        ;;
    5)
        echo "退出"
        exit 0
        ;;
    *)
        echo "无效选项"
        ;;
esac

