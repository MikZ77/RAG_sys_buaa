#!/bin/bash
# 后台批量处理MinerU输出增强

cd "$(dirname "$0")/.."
SCRIPT_DIR="$(pwd)"

# 日志文件
LOG_FILE="$SCRIPT_DIR/logs/enhance_mineru_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$SCRIPT_DIR/logs"

echo "=========================================="
echo "MinerU输出增强 - 后台处理"
echo "=========================================="
echo "开始时间: $(date)"
echo "日志文件: $LOG_FILE"
echo ""

# 在后台运行处理脚本
nohup python3 "$SCRIPT_DIR/scripts/enhance_all_mineru_outputs.py" >> "$LOG_FILE" 2>&1 &

PID=$!
echo "处理进程已启动，PID: $PID"
echo ""
echo "查看进度："
echo "  tail -f $LOG_FILE"
echo ""
echo "查看进程："
echo "  ps aux | grep enhance_all_mineru_outputs"
echo ""
echo "停止处理："
echo "  kill $PID"
echo ""
echo "=========================================="
