#!/bin/bash
# RAG System Environment Activation Script

echo "========================================="
echo "激活 RAG 系统环境 (rag_env)"
echo "========================================="
echo ""

# Source the bashrc
source /baai-cwm-vepfs/cwm/hong.li/.bashrc

# Activate conda environment
conda activate rag_env

# Show environment info
echo "环境信息："
python -c "
import torch
print(f'Python: {torch.__version__}')
print(f'PyTorch: {torch.__version__}')
print(f'CUDA Available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA Version: {torch.version.cuda}')
    print(f'GPU Device: {torch.cuda.get_device_name(0)}')
"

echo ""
echo "✓ 环境已激活！"
echo "位置: $(pwd)"
echo ""

# Change to the project directory
cd /baai-cwm-vepfs/cwm/hong.li/code/face/rag_system




