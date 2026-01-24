#!/bin/bash
# 检查MinerU增强处理进度

cd "$(dirname "$0")/.."
SCRIPT_DIR="$(pwd)"

echo "=========================================="
echo "MinerU输出增强 - 处理进度"
echo "=========================================="
echo ""

# 统计已处理的文件（可通过 MARKDOWN_INPUT_DIR 指定自定义目录，否则用 data/markdown_n）
MD_ROOT="${MARKDOWN_INPUT_DIR:-$SCRIPT_DIR/data/markdown_n}"
ENHANCED_MD=$(find "$MD_ROOT" -name "*_enhanced.md" 2>/dev/null | wc -l)
ENHANCED_JSON=$(find "$MD_ROOT" -name "*_content_list_enhanced.json" 2>/dev/null | wc -l)

echo "已生成增强文件："
echo "  - Markdown文件: $ENHANCED_MD 个"
echo "  - JSON文件: $ENHANCED_JSON 个"
echo ""

# 检查是否有处理进程在运行
if pgrep -f "enhance_all_mineru_outputs.py" > /dev/null; then
    echo "✓ 处理进程正在运行中"
    PID=$(pgrep -f "enhance_all_mineru_outputs.py" | head -1)
    echo "  进程ID: $PID"
    echo ""
    echo "查看实时日志："
    LATEST_LOG=$(ls -t "$SCRIPT_DIR/logs/enhance_"*.log 2>/dev/null | head -1)
    if [ -n "$LATEST_LOG" ]; then
        echo "  tail -f $LATEST_LOG"
    fi
else
    echo "⚠️  没有发现正在运行的处理进程"
    echo ""
    echo "查看最新日志："
    LATEST_LOG=$(ls -t "$SCRIPT_DIR/logs/enhance_"*.log 2>/dev/null | head -1)
    if [ -n "$LATEST_LOG" ]; then
        echo "  最后100行："
        tail -100 "$LATEST_LOG" | tail -20
    fi
fi

echo ""
echo "=========================================="
