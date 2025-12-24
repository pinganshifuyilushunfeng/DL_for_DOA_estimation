#!/bin/bash

# 完整实验流程脚本
# 包含数据生成、模型训练、评估和对比

set -e  # 遇到错误立即退出

echo "=========================================================================="
echo "           基于深度学习的DOA估计算法 - 完整实验流程"
echo "=========================================================================="
echo ""

# 颜色定义
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 1. 检查Python环境
echo -e "${BLUE}[步骤 1/6] 检查Python环境...${NC}"
python3 --version
if ! python3 -c "import torch" 2>/dev/null; then
    echo -e "${YELLOW}警告: PyTorch未安装，将跳过深度学习实验${NC}"
    SKIP_DL=true
else
    echo -e "${GREEN}✓ PyTorch已安装${NC}"
    python3 -c "import torch; print(f'  PyTorch version: {torch.__version__}')"
    SKIP_DL=false
fi
echo ""

# 2. 生成训练数据
if [ "$SKIP_DL" = false ]; then
    echo -e "${BLUE}[步骤 2/6] 生成训练数据...${NC}"
    if [ ! -f "data/processed/train_data.pkl" ]; then
        echo "  生成训练集（10000样本）..."
        python3 -c "from src.utils.data_generator import generate_training_data; generate_training_data()"
        echo -e "${GREEN}✓ 训练数据生成完成${NC}"
    else
        echo -e "${GREEN}✓ 训练数据已存在，跳过生成${NC}"
    fi
    echo ""
else
    echo -e "${YELLOW}[步骤 2/6] 跳过数据生成（PyTorch未安装）${NC}"
    echo ""
fi

# 3. 训练深度学习模型
if [ "$SKIP_DL" = false ]; then
    echo -e "${BLUE}[步骤 3/6] 训练深度学习模型...${NC}"

    # 训练CNN模型（轻量级，快速）
    echo "  训练CNN模型（20 epochs）..."
    python3 train.py --model cnn --epochs 20 --batch_size 64 --lr 0.001 2>&1 | tee results/cnn_training.log

    echo -e "${GREEN}✓ CNN模型训练完成${NC}"
    echo ""
else
    echo -e "${YELLOW}[步骤 3/6] 跳过模型训练（PyTorch未安装）${NC}"
    echo ""
fi

# 4. 运行传统算法实验
echo -e "${BLUE}[步骤 4/6] 运行传统算法实验...${NC}"
if [ ! -f "results/traditional_experiment_results.npz" ]; then
    python3 run_traditional_experiment_standalone.py 2>&1 | tee results/traditional_experiment.log
    echo -e "${GREEN}✓ 传统算法实验完成${NC}"
else
    echo -e "${GREEN}✓ 传统算法实验结果已存在${NC}"
fi
echo ""

# 5. 评估所有模型
echo -e "${BLUE}[步骤 5/6] 评估所有模型...${NC}"
if [ "$SKIP_DL" = false ]; then
    python3 evaluate.py --model all 2>&1 | tee results/evaluation.log
    echo -e "${GREEN}✓ 模型评估完成${NC}"
else
    echo -e "${YELLOW}跳过深度学习模型评估${NC}"
fi
echo ""

# 6. 生成报告和可视化
echo -e "${BLUE}[步骤 6/6] 生成实验报告...${NC}"
python3 generate_report.py
echo -e "${GREEN}✓ 报告生成完成${NC}"
echo ""

# 显示结果
echo "=========================================================================="
echo "                          实验完成！"
echo "=========================================================================="
echo ""
echo "生成的文件："
echo "  📊 results/figures/snr_comparison.png - SNR性能对比图"
echo "  📊 results/figures/performance_bars.png - 性能柱状图"
echo "  📊 results/figures/performance_table.png - 性能表格"
echo "  📄 results/实验报告总结.txt - 完整实验报告"
echo "  💾 results/traditional_experiment_results.npz - 传统算法数据"
if [ "$SKIP_DL" = false ]; then
    echo "  🤖 results/models/best_model.pth - 训练好的深度学习模型"
    echo "  📈 results/logs/ - 训练日志"
fi
echo ""
echo "=========================================================================="
