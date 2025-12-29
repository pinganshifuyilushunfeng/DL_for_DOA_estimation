# DOA估计实验框架

Direction of Arrival (DOA) Estimation Experiment Framework

---

## 特点

- **一个配置文件 = 一次完整实验**
- **配置驱动**：通过YAML文件定义所有参数
- **简单直接**：一个模型一个py文件，配置中直接指定
- **完整流程**：数据生成 → 模型训练 → 性能对比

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

```bash
python main.py run configs/experiments/exp1_baseline.yaml
```

---

## 项目结构

```
arrayprocess/
├── configs/
│   └── experiments/           # 实验配置（一个文件=一次实验）
│       └── exp1_baseline.yaml
│
├── src/
│   ├── models/               # 模型文件（一个模型一个py文件）
│   │   ├── cnn_doa.py       # CNN模型
│   │   ├── rnn_doa.py       # RNN模型（可选）
│   │   └── ...
│   ├── traditional/          # 传统算法
│   ├── data/
│   │   └── generator.py     # 数据生成器
│   └── utils/
│
├── main.py                   # 主入口
└── README.md
```

---

## 实验配置文件

一个配置文件定义一次完整实验：

```yaml
experiment:
  name: "实验名称"
  description: "实验描述"
  output_dir: "results/exp1"

dataset:
  num_antennas: 8
  num_sources: 2
  snr:
    train:
      range: [0, 20]
    test:
      mode: "stratified"  # 分层采样
      num_strata: 5
  train_samples: 10000
  test_samples: 2000

model:
  file: "cnn_doa"      # 模型文件名（对应 src/models/cnn_doa.py）
  class: "CNN_DOA"     # 模型类名
  params:              # 模型参数
    conv_channels: [64, 128, 256]
    fc_hidden: [512, 256]
    dropout: [0.5, 0.3]
    output_size: 181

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
```

---

## 如何添加新模型

### 方法1：创建新模型文件

**步骤1：创建模型文件**

```python
# src/models/my_model.py
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.fc1(x)
        x = self.fc2(x)
        return x
```

**步骤2：创建实验配置**

```yaml
# configs/experiments/exp2_my_model.yaml
experiment:
  name: "my_model_experiment"

model:
  file: "my_model"        # 对应 src/models/my_model.py
  class: "MyModel"        # 模型类名
  params:                 # 传递给 __init__ 的参数
    input_size: 128
    hidden_size: 256
    output_size: 181
```

**步骤3：运行实验**

```bash
python main.py run configs/experiments/exp2_my_model.yaml
```

### 方法2：使用现有模型，修改参数

复制现有配置，只修改模型参数：

```bash
cp configs/experiments/exp1_baseline.yaml configs/experiments/exp2_larger_cnn.yaml
```

编辑 `exp2_larger_cnn.yaml`：

```yaml
model:
  file: "cnn_doa"
  class: "CNN_DOA"
  params:
    conv_channels: [128, 256, 512]  # 更大的网络
    fc_hidden: [1024, 512]
```

---

## 算法说明

### 深度学习方法

- **CNN-DOA**: 卷积神经网络，从协方差矩阵学习空间谱

### 传统方法

- **MUSIC**: 子空间分解，高分辨率
- **ESPRIT**: 旋转不变性，无需谱搜索
- **Capon**: 最小方差无失真响应
- **Bartlett**: 传统波束形成器

---

## 使用示例

### 示例1：运行基线实验

```bash
python main.py run configs/experiments/exp1_baseline.yaml
```

### 示例2：查看所有实验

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
```

### 示例3：修改SNR范围

编辑配置文件：

```yaml
dataset:
  snr:
    train:
      range: [5, 15]  # 改为5-15dB
```

### 示例4：创建对比实验

```bash
# 实验1：小网络
cp exp1_baseline.yaml exp_small.yaml
# 修改 conv_channels: [32, 64, 128]

# 实验2：大网络
cp exp1_baseline.yaml exp_large.yaml
# 修改 conv_channels: [128, 256, 512]

# 运行对比
python main.py run configs/experiments/exp_small.yaml
python main.py run configs/experiments/exp_large.yaml
```

---

## 常见问题

### Q: 如何修改数据集大小？

编辑配置文件的 `dataset` 部分：

```yaml
dataset:
  train_samples: 5000  # 改为5000
  test_samples: 1000
```

### Q: 如何使用不同的传统算法？

编辑配置文件的 `comparison.traditional` 部分：

```yaml
comparison:
  traditional:
    - name: "MUSIC"
      enabled: true   # 启用
    - name: "ESPRIT"
      enabled: false  # 禁用
```

### Q: 实验结果保存在哪里？

保存在配置文件指定的 `experiment.output_dir` 中：
- `models/` - 训练的模型
- `figures/` - 可视化图表
- `reports/` - 对比报告
- `logs/` - 训练日志

---

## License

MIT License
