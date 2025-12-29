"""
Improved CNN Architecture for DOA Estimation
改进的CNN架构 - 目标: 打败传统算法

改进要点:
1. 更深的网络 (6个卷积块 vs 原来的3个)
2. 残差连接 (ResNet风格)
3. 通道注意力机制 (Squeeze-and-Excitation)
4. 更多的特征通道
5. 更好的正则化
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block 通道注意力机制"""

    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ResidualBlock(nn.Module):
    """带通道注意力的残差块"""

    def __init__(self, in_channels, out_channels, stride=1, use_se=True):
        super(ResidualBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # SE注意力
        self.use_se = use_se
        if use_se:
            self.se = SEBlock(out_channels)

        # 残差连接的投影层
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.shortcut(x)

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.use_se:
            out = self.se(out)

        out += identity
        out = F.relu(out)

        return out


class ImprovedCNN_DOA(nn.Module):
    """
    改进的CNN-DOA估计网络

    架构特点:
    - 6个残差块 (vs 原来的3个卷积层)
    - 通道数: 64 -> 128 -> 256 -> 512 -> 512 -> 512
    - 每个残差块包含通道注意力
    - Dropout正则化
    - 批归一化

    目标: RMSE < 1.5°, 超越MUSIC (1.586°)
    """

    def __init__(self, num_antennas=8, num_sources=2, grid_size=181):
        super(ImprovedCNN_DOA, self).__init__()

        self.num_antennas = num_antennas
        self.num_sources = num_sources
        self.grid_size = grid_size

        # 初始卷积层
        self.conv_init = nn.Conv2d(2, 64, kernel_size=3, padding=1, bias=False)
        self.bn_init = nn.BatchNorm2d(64)

        # 6个残差块 - 逐渐增加通道数
        self.res_block1 = ResidualBlock(64, 128, use_se=True)
        self.res_block2 = ResidualBlock(128, 128, use_se=True)

        self.res_block3 = ResidualBlock(128, 256, use_se=True)
        self.res_block4 = ResidualBlock(256, 256, use_se=True)

        self.res_block5 = ResidualBlock(256, 512, use_se=True)
        self.res_block6 = ResidualBlock(512, 512, use_se=True)

        # 全局平均池化
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 全连接层 - 更深的FC层
        self.fc1 = nn.Linear(512, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.dropout1 = nn.Dropout(0.5)

        self.fc2 = nn.Linear(512, 256)
        self.bn_fc2 = nn.BatchNorm1d(256)
        self.dropout2 = nn.Dropout(0.4)

        self.fc3 = nn.Linear(256, 128)
        self.bn_fc3 = nn.BatchNorm1d(128)
        self.dropout3 = nn.Dropout(0.3)

        # 输出层: 谱预测
        self.fc_spectrum = nn.Linear(128, grid_size)

    def forward(self, x):
        """
        前向传播

        Args:
            x: (batch_size, 2, num_antennas, num_antennas)

        Returns:
            spectrum: (batch_size, grid_size)
        """
        # 初始卷积
        x = F.relu(self.bn_init(self.conv_init(x)))

        # 残差块1-2 (64 -> 128)
        x = self.res_block1(x)
        x = self.res_block2(x)

        # 残差块3-4 (128 -> 256)
        x = self.res_block3(x)
        x = self.res_block4(x)

        # 残差块5-6 (256 -> 512)
        x = self.res_block5(x)
        x = self.res_block6(x)

        # 全局平均池化
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)

        # 全连接层
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout1(x)

        x = F.relu(self.bn_fc2(self.fc2(x)))
        x = self.dropout2(x)

        x = F.relu(self.bn_fc3(self.fc3(x)))
        x = self.dropout3(x)

        # 输出谱
        spectrum = self.fc_spectrum(x)

        return spectrum

    def get_num_params(self):
        """获取模型参数量"""
        return sum(p.numel() for p in self.parameters())


def test_improved_model():
    """测试改进的模型"""
    print("=" * 80)
    print("Testing Improved CNN_DOA Model")
    print("=" * 80)

    # 创建模型
    model = ImprovedCNN_DOA(num_antennas=8, num_sources=2, grid_size=181)

    # 模型信息
    num_params = model.get_num_params()
    print(f"\n✓ Model created successfully")
    print(f"  Total parameters: {num_params:,}")
    print(f"  Model size: ~{num_params * 4 / 1024 / 1024:.2f} MB (float32)")

    # 测试输入
    batch_size = 8
    x = torch.randn(batch_size, 2, 8, 8)

    print(f"\n✓ Testing forward pass")
    print(f"  Input shape: {x.shape}")

    # 前向传播
    model.eval()
    with torch.no_grad():
        output = model(x)

    print(f"  Output shape: {output.shape}")
    print(f"  Output range: [{output.min():.3f}, {output.max():.3f}]")

    # 对比原始模型
    print(f"\n✓ Comparison with baseline CNN_DOA:")
    from cnn_doa import CNN_DOA
    baseline = CNN_DOA(num_antennas=8, num_sources=2, grid_size=181)
    baseline_params = sum(p.numel() for p in baseline.parameters())

    print(f"  Baseline parameters: {baseline_params:,}")
    print(f"  Improved parameters: {num_params:,}")
    print(f"  Increase: {num_params / baseline_params:.2f}x")

    print("\n" + "=" * 80)
    print("✓ All tests passed!")
    print("=" * 80)


if __name__ == "__main__":
    test_improved_model()
