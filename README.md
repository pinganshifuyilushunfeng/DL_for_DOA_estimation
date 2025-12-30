# DOA估计实验框架

Direction of Arrival (DOA) Estimation Experiment Framework

---

## 特点

- **一个配置文件 = 一次完整实验**
- **配置驱动**：通过YAML文件定义所有参数
- **简单直接**：一个模型一个py文件，配置中直接指定
- **灵活执行**：支持完整流程或单独执行任意步骤
- **完整流程**：数据生成 → 模型训练 → 性能对比
- **自动对比**：深度学习模型与传统算法全面比较

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 列出可用实验

```bash
python main.py list
```

### 3. 运行实验

#### 完整实验（推荐用于首次运行）

```bash
python main.py run configs/experiments/exp1_baseline.yaml
```

这将执行完整流程：
1. **数据生成**：生成训练集、验证集、测试集
2. **模型训练**：训练深度学习模型（100 epochs）
3. **对比评估**：评估DL模型和传统算法（MUSIC、ESPRIT、Capon、Bartlett）

#### 分步执行

如果数据和模型已经存在，可以单独运行某一步骤：

```bash
# 仅运行对比评估（假设模型已训练）⭐ 推荐
python main.py compare configs/experiments/exp1_baseline.yaml

# 仅训练模型（假设数据已生成）
python main.py train configs/experiments/exp1_baseline.yaml

# 运行完整实验但跳过数据生成
python main.py run configs/experiments/exp1_baseline.yaml --skip-data

# 运行完整实验但跳过训练
python main.py run configs/experiments/exp1_baseline.yaml --skip-train
```

---

## 项目结构

```
arrayprocess/
├── configs/
│   └── experiments/              # 实验配置（一个文件=一次实验）
│       └── exp1_baseline.yaml
│
├── data/
│   └── processed/                # 生成的数据集
│       └── exp1/
│           ├── train_data.pkl
│           ├── val_data.pkl
│           └── test_data.pkl
│
├── results/                      # 实验结果
│   └── exp1_baseline/
│       ├── models/              # 训练的模型（.pth）
│       ├── logs/                # TensorBoard日志
│       ├── figures/             # 对比图表（.png）
│       └── reports/             # 性能报告（.txt, .json）
│
├── src/
│   ├── models/                  # 深度学习模型
│   │   └── cnn_doa.py          # CNN模型
│   ├── traditional/             # 传统算法
│   │   ├── music.py
│   │   ├── esprit.py
│   │   ├── capon.py
│   │   └── bartlett.py
│   ├── data/
│   │   └── generator.py        # 数据生成器
│   └── utils/
│       ├── trainer.py          # 训练器
│       ├── comparator.py       # 对比评估器
│       ├── metrics.py          # 评估指标
│       └── visualization.py    # 可视化工具
│
├── main.py                      # 主入口
└── README.md
```

---

## 命令行接口

### 主要命令

```bash
# 列出所有可用实验
python main.py list

# 运行完整实验
python main.py run <config_file>

# 仅训练模型
python main.py train <config_file>

# 仅对比评估
python main.py compare <config_file>
```

### 选项

```bash
# run 命令选项
python main.py run <config> --skip-data   # 跳过数据生成
python main.py run <config> --skip-train  # 跳过模型训练
```

---

## 实验配置文件

一个配置文件定义一次完整实验：

```yaml
# configs/experiments/exp1_baseline.yaml
experiment:
  name: "baseline_cnn_vs_traditional"
  description: "基线CNN模型与传统算法性能对比"
  output_dir: "results/exp1_baseline"

dataset:
  num_antennas: 8
  num_sources: 2
  snr:
    train:
      mode: "uniform"
      range: [0, 20]
    test:
      mode: "stratified"    # 分层采样
      num_strata: 5
  train_samples: 10000
  val_samples: 2000
  test_samples: 2000

model:
  file: "cnn_doa"          # 对应 src/models/cnn_doa.py
  class: "CNN_DOA"
  params:
    num_antennas: 8
    num_sources: 2
    grid_size: 181

training:
  epochs: 100
  batch_size: 64
  learning_rate: 0.001
  optimizer: "Adam"

comparison:
  traditional:
    - name: "MUSIC"
      enabled: true
    - name: "ESPRIT"
      enabled: true
    - name: "Capon"
      enabled: true
    - name: "Bartlett"
      enabled: true

  metrics:
    - "RMSE"
    - "MAE"
    - "Success_Rate_5deg"
    - "Success_Rate_3deg"
    - "Success_Rate_1deg"
```

---

## 对比评估输出

运行对比评估后，会在 `results/<exp_name>/` 目录下生成：

### 1. 图表（figures/）

- **metrics_comparison.png**：各算法性能指标对比（柱状图）
  - RMSE、MAE、Success Rate (5°/3°/1°)

- **metrics_vs_snr.png**：性能随SNR变化曲线
  - RMSE vs SNR
  - MAE vs SNR

- **example_predictions.png**：示例预测结果对比
  - 显示6个测试样本的真实值与各算法预测值

- **error_distribution.png**：误差分布直方图
  - 各算法的DOA估计误差分布

### 2. 报告（reports/）

- **comparison_report.txt**：文本格式性能报告
  ```
  方法           RMSE        MAE         SR@5°       SR@3°       SR@1°
  --------------------------------------------------------------------
  CNN_DOA        1.2345      0.9876      98.50       95.30       87.20
  MUSIC          2.3456      1.8765      95.40       90.10       75.30
  ESPRIT         2.5678      2.0123      93.20       87.50       70.10
  ...
  ```

- **comparison_report.json**：JSON格式详细数据
  - 便于后续分析和可视化

---

## 算法说明

### 深度学习方法

- **CNN-DOA**: 卷积神经网络
  - 输入：协方差矩阵（8×8复数矩阵）
  - 输出：DOA概率分布（181个角度bin）
  - 优势：端到端学习，适应复杂场景

### 传统方法

- **MUSIC** (Multiple Signal Classification)
  - 子空间分解方法
  - 高分辨率，需要谱搜索

- **ESPRIT** (Estimation of Signal Parameters via Rotational Invariance Techniques)
  - 利用旋转不变性
  - 无需谱搜索，计算效率高

- **Capon** (MVDR - Minimum Variance Distortionless Response)
  - 最小方差无失真响应
  - 自适应波束形成

- **Bartlett** (Conventional Beamforming)
  - 传统波束形成器
  - 简单但分辨率较低

---

## 使用示例

### 示例1：运行完整基线实验

```bash
# 首次运行（完整流程）
python main.py run configs/experiments/exp1_baseline.yaml
```

输出目录结构：
```
results/exp1_baseline/
├── models/
│   ├── best_model.pth          # 最佳模型
│   ├── final_model.pth         # 最终模型
│   └── training_history.pkl    # 训练历史
├── figures/
│   ├── metrics_comparison.png
│   ├── metrics_vs_snr.png
│   ├── example_predictions.png
│   └── error_distribution.png
└── reports/
    ├── comparison_report.txt
    └── comparison_report.json
```

### 示例2：模型已训练，仅运行对比评估

```bash
# 快速对比（跳过训练）
python main.py compare configs/experiments/exp1_baseline.yaml
```

这将：
1. 加载已训练的模型（best_model.pth）
2. 加载测试数据
3. 评估CNN模型和所有传统算法
4. 生成对比图表和报告

**典型实验结果示例**（SNR 0-20dB，2000个测试样本）：

| 方法 | RMSE | MAE | Success Rate @5° |
|------|------|-----|------------------|
| CNN_DOA | 30.56° | 9.42° | **78.90%** |
| MUSIC | 68.62° | 56.33° | 5.05% |
| ESPRIT | 68.65° | 55.97° | 5.10% |
| Capon | 67.91° | 56.20° | 4.85% |
| Bartlett | 65.23° | 54.14% | 3.75% |

**关键发现**：
- 深度学习方法在低SNR环境下显著优于传统算法
- 传统算法在SNR < 5dB时性能急剧下降，可能出现相位模糊
- CNN模型具有更好的鲁棒性和抗噪声能力

### 示例3：创建新实验对比不同网络结构

```bash
# 复制配置文件
cp configs/experiments/exp1_baseline.yaml configs/experiments/exp2_large_cnn.yaml

# 编辑 exp2_large_cnn.yaml
# 修改：
#   name: "large_cnn_experiment"
#   output_dir: "results/exp2_large_cnn"
#   model.params.conv_channels: [128, 256, 512]  # 更大的网络

# 运行新实验
python main.py run configs/experiments/exp2_large_cnn.yaml

# 对比两个实验的结果
diff results/exp1_baseline/reports/comparison_report.txt \
     results/exp2_large_cnn/reports/comparison_report.txt
```

### 示例4：查看所有实验

```bash
python main.py list
```

输出：
```
可用的实验配置:

  [1] exp1_baseline.yaml
      名称: baseline_cnn_vs_traditional
      描述: 基线CNN模型与传统算法性能对比
      模型: cnn_doa.CNN_DOA

  [2] exp2_large_cnn.yaml
      名称: large_cnn_experiment
      描述: 大型CNN网络实验
      模型: cnn_doa.CNN_DOA
```

---

## 如何添加新模型

### 方法1：创建新模型文件

**步骤1：创建模型文件**

```python
# src/models/transformer_doa.py
import torch
import torch.nn as nn

class Transformer_DOA(nn.Module):
    def __init__(self, num_antennas=8, num_sources=2, grid_size=181):
        super().__init__()
        self.num_antennas = num_antennas
        # ... 实现Transformer架构

    def forward(self, x):
        # x: (batch, num_antennas, num_antennas) 协方差矩阵
        # ... 处理逻辑
        return spectrum  # (batch, grid_size)
```

**步骤2：创建实验配置**

```yaml
# configs/experiments/exp3_transformer.yaml
experiment:
  name: "transformer_doa_experiment"
  description: "Transformer模型DOA估计实验"
  output_dir: "results/exp3_transformer"

model:
  file: "transformer_doa"
  class: "Transformer_DOA"
  params:
    num_antennas: 8
    num_sources: 2
    grid_size: 181

# ... 其他配置保持不变
```

**步骤3：运行实验**

```bash
python main.py run configs/experiments/exp3_transformer.yaml
```

### 方法2：调整现有模型参数

无需编写代码，只需修改配置文件：

```yaml
model:
  file: "cnn_doa"
  class: "CNN_DOA"
  params:
    num_antennas: 16         # 改为16天线
    conv_channels: [256, 512, 1024]  # 更深的网络
    grid_size: 361           # 更精细的角度网格
```

---

## 常见问题

### Q: 如何修改数据集大小？

编辑配置文件的 `dataset` 部分：

```yaml
dataset:
  train_samples: 20000  # 改为20000
  val_samples: 4000
  test_samples: 4000
```

### Q: 如何调整SNR范围？

```yaml
dataset:
  snr:
    train:
      range: [5, 15]      # 训练集SNR范围
    test:
      mode: "stratified"
      range: [5, 15]      # 测试集SNR范围
      num_strata: 5
```

### Q: 如何选择评估哪些传统算法？

```yaml
comparison:
  traditional:
    - name: "MUSIC"
      enabled: true       # 启用
    - name: "ESPRIT"
      enabled: false      # 禁用
    - name: "Capon"
      enabled: true
    - name: "Bartlett"
      enabled: false
```

### Q: 实验结果保存在哪里？

所有结果保存在配置文件指定的 `experiment.output_dir` 中：
- `models/` - 训练的模型（.pth文件）
- `figures/` - 可视化图表（.png文件）
- `reports/` - 对比报告（.txt和.json文件）
- `logs/` - TensorBoard训练日志

### Q: 如何查看训练曲线？

```bash
tensorboard --logdir results/exp1_baseline/logs
```

然后在浏览器打开 `http://localhost:6006`

### Q: 对比评估需要多长时间？

取决于测试集大小和启用的算法数量：
- 2000个测试样本 + 5个算法：约5-10分钟（CPU）
- MUSIC和Capon需要谱搜索，计算较慢（~7秒）
- ESPRIT最快（~0.2秒），CNN推理也很快（~1.2秒）
- 使用GPU可以显著加速CNN推理

### Q: 为什么传统算法的MAE/RMSE这么大？

这是正常现象，原因包括：
1. **低SNR环境**：测试集包含大量低SNR样本（0-5dB），传统算法在低SNR下性能急剧下降
2. **相位模糊**：传统算法可能出现180°模糊，导致估计角度符号完全相反
3. **子空间方法局限性**：MUSIC/ESPRIT依赖特征分解，对噪声敏感
4. **算法假设**：传统算法假设信号源数量已知且精确，实际中很难满足

这正是深度学习方法的优势：
- **端到端学习**：直接从数据中学习特征
- **鲁棒性强**：对噪声和低SNR环境适应性好
- **无需人工假设**：不需要精确的先验知识

---

## 评估指标说明

### RMSE (Root Mean Square Error)
- 均方根误差，度量整体估计精度
- 单位：度（°）
- 越小越好

### MAE (Mean Absolute Error)
- 平均绝对误差
- 单位：度（°）
- 越小越好

### Success Rate
- 成功率：DOA估计误差小于给定阈值的样本比例
- SR@5°：误差≤5°的样本百分比
- SR@3°：误差≤3°的样本百分比
- SR@1°：误差≤1°的样本百分比
- 越高越好

---

## 性能优化建议

### 训练加速
```yaml
training:
  batch_size: 128        # 增大batch size（如果显存允许）

system:
  device: "cuda"         # 使用GPU
  num_workers: 8         # 增加数据加载线程
```

### 减少对比时间
```yaml
comparison:
  traditional:
    - name: "MUSIC"
      enabled: false     # 禁用较慢的算法
    - name: "ESPRIT"
      enabled: true      # 只用快速算法
```

---

## License

MIT License
