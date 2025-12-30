"""
CNN-based DOA Estimation Model
基于卷积神经网络的DOA估计模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN_DOA(nn.Module):
    """
    CNN-based DOA估计网络
    输入: 协方差矩阵的实部和虚部
    输出: DOA角度估计
    """

    def __init__(self, num_antennas=8, num_sources=2, grid_size=181):
        """
        初始化CNN模型

        Args:
            num_antennas: 天线阵元数量
            num_sources: 信号源数量
            grid_size: 角度网格大小（用于分类方法）
        """
        super(CNN_DOA, self).__init__()

        self.num_antennas = num_antennas
        self.num_sources = num_sources
        self.grid_size = grid_size

        # 输入: 2通道（实部+虚部） x num_antennas x num_antennas
        # 卷积层
        self.conv1 = nn.Conv2d(2, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)

        # 全局平均池化
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 全连接层
        self.fc1 = nn.Linear(256, 512)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(0.3)

        # 输出层：每个grid点的二分类（logits输出，不加sigmoid）
        # 使用BCEWithLogitsLoss时不需要在模型中加sigmoid
        self.fc_spectrum = nn.Linear(256, grid_size)

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入张量 (batch_size, 2, num_antennas, num_antennas)

        Returns:
            logits: 每个角度的logits (batch_size, grid_size)
                   使用BCEWithLogitsLoss训练，推理时需要sigmoid转为概率
        """
        # 卷积层
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        # 全局平均池化
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)

        # 全连接层
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)

        # 输出logits（不加sigmoid，交给BCEWithLogitsLoss处理）
        logits = self.fc_spectrum(x)

        return logits


class DeepCNN_DOA(nn.Module):
    """
    更深的CNN模型，用于复杂场景
    """

    def __init__(self, num_antennas=8, num_sources=2, grid_size=181):
        super(DeepCNN_DOA, self).__init__()

        self.num_antennas = num_antennas
        self.num_sources = num_sources
        self.grid_size = grid_size

        # 残差块
        self.conv1 = nn.Conv2d(2, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)

        # 残差层
        self.res_block1 = self._make_res_block(64, 128)
        self.res_block2 = self._make_res_block(128, 256)
        self.res_block3 = self._make_res_block(256, 512)

        # 全局平均池化
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 全连接层
        self.fc1 = nn.Linear(512, 512)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(0.3)
        # 输出logits用于二分类
        self.fc_spectrum = nn.Linear(256, grid_size)

    def _make_res_block(self, in_channels, out_channels):
        """创建残差块"""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        # 初始卷积
        x = F.relu(self.bn1(self.conv1(x)))

        # 残差块
        identity = x
        x = self.res_block1(x)
        if identity.shape[1] != x.shape[1]:
            identity = F.interpolate(identity, size=x.shape[2:])
            identity = F.pad(identity, (0, 0, 0, 0, 0, x.shape[1] - identity.shape[1]))
        x = F.relu(x + identity)

        identity = x
        x = self.res_block2(x)
        if identity.shape[1] != x.shape[1]:
            identity = F.pad(identity, (0, 0, 0, 0, 0, x.shape[1] - identity.shape[1]))
        x = F.relu(x + identity)

        identity = x
        x = self.res_block3(x)
        if identity.shape[1] != x.shape[1]:
            identity = F.pad(identity, (0, 0, 0, 0, 0, x.shape[1] - identity.shape[1]))
        x = F.relu(x + identity)

        # 全局池化和全连接
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        spectrum = self.fc_spectrum(x)

        return spectrum


def test_cnn_model():
    """测试CNN模型"""
    print("Testing CNN_DOA Model...")

    # 创建模型
    model = CNN_DOA(num_antennas=8, num_sources=2, grid_size=181)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

    # 测试输入
    batch_size = 4
    x = torch.randn(batch_size, 2, 8, 8)

    # 前向传播
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")

    # 测试深度模型
    print("\nTesting DeepCNN_DOA Model...")
    deep_model = DeepCNN_DOA(num_antennas=8, num_sources=2, grid_size=181)
    print(f"Deep model parameters: {sum(p.numel() for p in deep_model.parameters())}")

    output = deep_model(x)
    print(f"Deep model output shape: {output.shape}")


if __name__ == "__main__":
    test_cnn_model()
