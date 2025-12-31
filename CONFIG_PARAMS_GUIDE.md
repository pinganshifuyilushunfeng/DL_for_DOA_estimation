# 实验配置参数完全指南

本文档说明 `exp1_baseline.yaml` 配置文件中的所有参数（共 **53 个参数**）

---

## 📋 参数分类总览

| 分类 | 参数数量 | 说明 |
|------|---------|------|
| **experiment** | 3 | 实验基本信息 |
| **dataset** | 16 | 数据集生成配置 |
| **model** | 5 | 模型架构配置 |
| **training** | 12 | 训练过程配置 |
| **comparison** | 13 | 算法对比配置 |
| **system** | 4 | 系统环境配置 |
| **总计** | **53** | 涵盖实验全流程 |

---

## 1️⃣ 实验基本信息 (experiment) - 3 个参数

```yaml
experiment:
  name: "baseline_cnn_vs_traditional"          # 实验名称
  description: "基线CNN模型与传统算法性能对比"    # 实验描述
  output_dir: "results/exp1_baseline"          # 结果输出目录
```

**说明**：定义实验的基本元信息和输出位置

---

## 2️⃣ 数据集配置 (dataset) - 16 个参数

### 2.1 阵列参数 (4 个)
```yaml
dataset:
  num_antennas: 8          # 天线阵元数量
  num_sources: 2           # 信号源数量
  wavelength: 1.0          # 波长（归一化为1）
  element_spacing: 0.5     # 阵元间距（波长的倍数，0.5表示半波长间距）
```

### 2.2 信号参数 (3 个)
```yaml
  snapshots: 100           # 每个样本的快拍数
  doa_range: [-90, 90]     # DOA角度范围（度）
  min_separation: 10       # 信号源之间的最小角度间隔（度）
```

### 2.3 SNR配置 (6 个)
```yaml
  snr:
    train:
      mode: "uniform"      # 训练集SNR采样模式（uniform=均匀分布）
      range: [0, 20]       # 训练集SNR范围（dB）
    val:
      mode: "uniform"      # 验证集SNR采样模式
      range: [0, 20]       # 验证集SNR范围（dB）
    test:
      mode: "stratified"   # 测试集SNR采样模式（stratified=分层采样）
      range: [0, 20]       # 测试集SNR范围（dB）
      num_strata: 5        # 分层数量（测试集会均匀分为5层）
```

**说明**：
- `uniform` 模式：SNR在指定范围内均匀随机采样
- `stratified` 模式：将SNR范围分层，每层均匀采样，确保各SNR区间的样本均衡

### 2.4 数据集大小 (3 个)
```yaml
  train_samples: 10000     # 训练集样本数
  val_samples: 2000        # 验证集样本数
  test_samples: 2000       # 测试集样本数
```

**总样本量**：14000 个样本

---

## 3️⃣ 模型配置 (model) - 5 个参数

```yaml
model:
  file: "cnn_doa"          # 模型文件名（对应 src/models/cnn_doa.py）
  class: "CNN_DOA"         # 模型类名

  params:                  # 模型超参数
    num_antennas: 8        # 输入：天线数量
    num_sources: 2         # 输出：信号源数量
    grid_size: 181         # 角度网格大小（-90°到90°，每度一个点）
```

**说明**：
- `grid_size=181` 表示将[-90°, 90°]分为181个点，每度一个采样点
- 模型输出是长度为181的概率分布，表示每个角度有信号源的概率

---

## 4️⃣ 训练配置 (training) - 12 个参数

### 4.1 基础训练参数 (5 个)
```yaml
training:
  epochs: 100              # 训练轮数
  batch_size: 64           # 批次大小
  learning_rate: 0.001     # 初始学习率
  optimizer: "Adam"        # 优化器类型
  weight_decay: 1.0e-5     # L2正则化系数（防止过拟合）
```

### 4.2 学习率调度 (4 个)
```yaml
  lr_scheduler:
    type: "ReduceLROnPlateau"  # 学习率调度器类型
    patience: 5                # 验证损失不改善的容忍轮数
    factor: 0.5                # 学习率衰减因子（新LR = 旧LR × 0.5）
    min_lr: 1.0e-6             # 最小学习率
```

**说明**：当验证损失连续5轮不下降时，学习率减半，但不低于1e-6

### 4.3 早停和保存 (3 个)
```yaml
  early_stopping:
    enabled: false         # 是否启用早停（当前未启用）
    patience: 15           # 早停容忍轮数

  save_best_only: true     # 只保存验证损失最优的模型
  log_interval: 1          # 日志记录间隔（每1轮记录一次）
```

---

## 5️⃣ 算法对比配置 (comparison) - 13 个参数

### 5.1 对比算法选择 (5 个)
```yaml
comparison:
  deep_learning:
    enabled: true          # 是否包含深度学习模型

  traditional:             # 传统算法列表（4个）
    - name: "MUSIC"
      enabled: true
      params:
        angle_grid_size: 361

    - name: "ESPRIT"
      enabled: true
      params:
        method: "ls"       # 最小二乘法

    - name: "Capon"
      enabled: true
      params:
        angle_grid_size: 361

    - name: "Bartlett"
      enabled: true
      params:
        angle_grid_size: 361
```

### 5.2 评估指标 (1 个列表)
```yaml
  metrics:
    - "RMSE"                      # 均方根误差
    - "MAE"                       # 平均绝对误差
    - "Success_Rate_5deg"         # 5度内成功率
    - "Success_Rate_3deg"         # 3度内成功率
    - "Success_Rate_1deg"         # 1度内成功率
```

### 5.3 性能测试参数 (4 个) 🆕
```yaml
  performance_test:
    snr_test_range: [-10, 20, 5]         # SNR测试：从-10dB到20dB，步长5dB
                                          # 测试点：-10, -5, 0, 5, 10, 15, 20 (共7个点)

    snapshot_test_range: [10, 20, 50, 100, 200, 500]  # 快拍数测试（6个点）

    num_test_samples: 200                # 每个测试点的样本数

    fixed_snr_for_snapshot_test: 10      # 快拍数测试时固定SNR为10dB
```

**说明**：
- **SNR性能曲线**：在不同SNR下（-10到20dB），每个SNR点测试200个样本
- **快拍数性能曲线**：在固定SNR=10dB下，测试不同快拍数的性能

### 5.4 可视化参数 (3 个)
```yaml
  visualize:
    enabled: true          # 启用可视化
    dpi: 300               # 图像分辨率
    num_samples: 6         # 展示的样本数量
```

---

## 6️⃣ 系统配置 (system) - 4 个参数

```yaml
system:
  device: "auto"           # 计算设备（auto=自动选择GPU/CPU）
  num_workers: 4           # 数据加载的并行线程数
  seed: 42                 # 随机种子（确保可重复性）
  deterministic: true      # 使用确定性算法（牺牲性能换取可重复性）
```

---

## 📊 参数统计总结

### 按重要性分类

| 级别 | 参数类别 | 说明 |
|------|---------|------|
| 🔴 **核心** | `num_antennas`, `num_sources`, `snapshots`, `train_samples` | 决定实验规模 |
| 🟡 **调优** | `learning_rate`, `batch_size`, `epochs` | 影响训练效果 |
| 🟢 **辅助** | `dpi`, `log_interval`, `num_workers` | 影响体验和效率 |

### 按用途分类

| 用途 | 参数数量 | 参数类别 |
|------|---------|---------|
| **数据生成** | 16 | dataset下的所有参数 |
| **模型训练** | 17 | model + training |
| **性能评估** | 13 | comparison |
| **实验管理** | 7 | experiment + system |

---

## 🎯 常见修改场景

### 场景1：增加数据量
```yaml
dataset:
  train_samples: 50000    # 原10000 → 增加到50000
  val_samples: 5000       # 原2000 → 增加到5000
  test_samples: 5000      # 原2000 → 增加到5000
```

### 场景2：更严格的测试（低SNR）
```yaml
dataset:
  snr:
    train:
      range: [-10, 20]    # 原[0, 20] → 扩展到[-10, 20]
    test:
      range: [-10, 20]

comparison:
  performance_test:
    snr_test_range: [-20, 20, 2]  # 更密集的测试点
```

### 场景3：增加信号源数量
```yaml
dataset:
  num_sources: 3          # 原2 → 增加到3
  min_separation: 15      # 3个源需要更大间隔

model:
  params:
    num_sources: 3        # 模型参数同步修改
```

### 场景4：更快的实验迭代
```yaml
dataset:
  train_samples: 1000     # 减少样本快速测试
  val_samples: 200
  test_samples: 200

training:
  epochs: 20              # 减少训练轮数
  batch_size: 128         # 增大批次加速训练

comparison:
  performance_test:
    num_test_samples: 50  # 减少测试样本
```

---

## ✅ 配置文件健康检查

运行以下命令检查配置完整性：
```bash
python check_config_params.py
```

预期输出：
```
✅ 所有必需参数都已配置！
总参数数量: 53
  - 已配置: 53
  - 缺失: 0
```

---

## 📝 注意事项

1. **参数一致性**：
   - `dataset.num_antennas` 必须等于 `model.params.num_antennas`
   - `dataset.num_sources` 必须等于 `model.params.num_sources`

2. **硬件限制**：
   - `batch_size` 过大可能导致GPU内存不足
   - `num_workers` 建议设置为CPU核心数的一半

3. **时间估算**：
   - 生成10000个样本约需：**1-2分钟**
   - 训练100轮约需：**10-30分钟**（取决于GPU）
   - 对比测试约需：**5-10分钟**

4. **存储空间**：
   - 14000个样本约占用：**100-500 MB**
   - 训练日志和模型：**50-100 MB**
   - 结果图表：**10-20 MB**
   - **总计**：约 **200-700 MB**

---

## 🚀 快速使用

```bash
# 1. 检查配置
python check_config_params.py

# 2. 运行完整实验
python main.py run configs/experiments/exp1_baseline.yaml

# 3. 只运行对比评估（使用配置文件）
python compare.py --config configs/experiments/exp1_baseline.yaml

# 4. 生成数据（使用配置文件）
python -m src.utils.data_generator --config configs/experiments/exp1_baseline.yaml
```

---

**文档版本**：v1.0
**更新日期**：2025-12-31
**适用配置**：`configs/experiments/exp1_baseline.yaml`
