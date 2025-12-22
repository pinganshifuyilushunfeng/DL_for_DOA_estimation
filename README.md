# 基于深度学习的谱估计算法研究

## 项目简介

本项目实现了基于深度学习的谱估计算法，并与传统谱估计算法进行了全面对比分析。

## 目录结构

```
arrayprocess/
├── src/                          # 源代码目录
│   ├── traditional/              # 传统算法实现
│   │   ├── music.py             # MUSIC算法
│   │   ├── esprit.py            # ESPRIT算法
│   │   ├── bartlett.py          # Bartlett算法
│   │   └── capon.py             # Capon算法
│   ├── models/                   # 深度学习模型
│   │   ├── cnn_doa.py           # CNN-based DOA估计
│   │   ├── rnn_doa.py           # RNN-based DOA估计
│   │   └── hybrid_model.py      # 混合模型
│   └── utils/                    # 工具函数
│       ├── data_generator.py    # 数据生成
│       ├── preprocessing.py     # 数据预处理
│       ├── metrics.py           # 评估指标
│       └── visualization.py     # 可视化工具
├── data/                         # 数据目录
│   ├── raw/                     # 原始数据
│   └── processed/               # 处理后的数据
├── results/                      # 结果目录
│   ├── figures/                 # 图表
│   ├── metrics/                 # 评估指标
│   └── models/                  # 训练好的模型
├── notebooks/                    # Jupyter notebooks
├── config/                       # 配置文件
│   └── config.yaml              # 实验配置
├── train.py                      # 训练脚本
├── evaluate.py                   # 评估脚本
├── compare.py                    # 对比分析脚本
├── requirements.txt              # Python依赖
└── 实验报告.md                   # 实验报告文档
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 数据生成

```bash
python -c "from src.utils.data_generator import generate_training_data; generate_training_data()"
```

### 2. 训练深度学习模型

```bash
python train.py --model cnn --epochs 100 --batch_size 64
```

### 3. 评估和对比

```bash
python evaluate.py --model all
python compare.py --output results/comparison.pdf
```

### 4. 查看结果

训练结果和对比分析图表保存在 `results/` 目录下。

## 算法说明

### 传统算法

1. **MUSIC (Multiple Signal Classification)**: 基于子空间分解的高分辨率谱估计
2. **ESPRIT (Estimation of Signal Parameters via Rotational Invariance Techniques)**: 利用阵列旋转不变性
3. **Bartlett**: 传统波束形成方法
4. **Capon (MVDR)**: 最小方差无失真响应

### 深度学习算法

1. **CNN-based**: 利用卷积神经网络提取空间特征
2. **RNN-based**: 利用循环神经网络处理时序信息
3. **Hybrid**: 结合CNN和RNN的优势

## 实验报告

详细的实验报告请查看 [实验报告.md](./实验报告.md)

## 参考文献

1. Schmidt, R. O. (1986). Multiple emitter location and signal parameter estimation
2. Roy, R., & Kailath, T. (1989). ESPRIT-estimation of signal parameters via rotational invariance techniques
3. 相关深度学习论文...

## 许可证

MIT License
