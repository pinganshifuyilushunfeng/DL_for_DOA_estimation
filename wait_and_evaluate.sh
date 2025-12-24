#!/bin/bash

# 等待训练完成并自动评估

echo "等待训练完成..."
echo "训练进度可以查看: tail -f results/cnn_training.log"
echo ""

# 等待模型文件生成
while [ ! -f "results/models/best_model.pth" ]; do
    sleep 5
done

echo "✓ 模型训练完成！"
echo ""

# 运行完整评估
echo "开始运行完整评估..."
python3 complete_dl_experiment.py

echo ""
echo "✓ 深度学习实验全部完成！"
