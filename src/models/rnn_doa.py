"""
RNN-based DOA Estimation Model
基于循环神经网络的DOA估计模型（处理时序信息）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RNN_DOA(nn.Module):
    """
    RNN-based DOA估计网络
    适用于处理时序快拍数据
    """

    def __init__(self, num_antennas=8, num_sources=2, grid_size=181, hidden_size=256):
        """
        初始化RNN模型

        Args:
            num_antennas: 天线阵元数量
            num_sources: 信号源数量
            grid_size: 角度网格大小
            hidden_size: LSTM隐藏层大小
        """
        super(RNN_DOA, self).__init__()

        self.num_antennas = num_antennas
        self.num_sources = num_sources
        self.grid_size = grid_size
        self.hidden_size = hidden_size

        # 输入特征维度：实部+虚部
        input_size = num_antennas * 2

        # LSTM层
        self.lstm1 = nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
        self.lstm2 = nn.LSTM(hidden_size * 2, hidden_size, batch_first=True, bidirectional=True)

        # 注意力层
        self.attention = nn.Linear(hidden_size * 2, 1)

        # 全连接层
        self.fc1 = nn.Linear(hidden_size * 2, 512)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(0.3)
        self.fc_spectrum = nn.Linear(256, grid_size)

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入张量 (batch_size, num_snapshots, num_antennas, 2)
               其中2代表实部和虚部

        Returns:
            spectrum: 预测的谱 (batch_size, grid_size)
        """
        batch_size, num_snapshots, num_antennas, _ = x.shape

        # 重塑输入: (batch_size, num_snapshots, num_antennas * 2)
        x = x.view(batch_size, num_snapshots, -1)

        # LSTM层
        lstm_out1, _ = self.lstm1(x)
        lstm_out2, _ = self.lstm2(lstm_out1)

        # 注意力机制
        attention_weights = F.softmax(self.attention(lstm_out2), dim=1)
        attended = torch.sum(attention_weights * lstm_out2, dim=1)

        # 全连接层
        x = F.relu(self.fc1(attended))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        spectrum = self.fc_spectrum(x)

        return spectrum


class GRU_DOA(nn.Module):
    """
    GRU-based DOA估计网络
    相比LSTM更轻量级
    """

    def __init__(self, num_antennas=8, num_sources=2, grid_size=181, hidden_size=256):
        super(GRU_DOA, self).__init__()

        self.num_antennas = num_antennas
        self.num_sources = num_sources
        self.grid_size = grid_size
        self.hidden_size = hidden_size

        input_size = num_antennas * 2

        # GRU层
        self.gru1 = nn.GRU(input_size, hidden_size, batch_first=True, bidirectional=True)
        self.gru2 = nn.GRU(hidden_size * 2, hidden_size, batch_first=True, bidirectional=True)

        # 全连接层
        self.fc1 = nn.Linear(hidden_size * 2, 512)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(0.3)
        self.fc_spectrum = nn.Linear(256, grid_size)

    def forward(self, x):
        batch_size, num_snapshots, num_antennas, _ = x.shape
        x = x.view(batch_size, num_snapshots, -1)

        # GRU层
        gru_out1, _ = self.gru1(x)
        gru_out2, h_n = self.gru2(gru_out1)

        # 使用最后的隐藏状态
        # h_n shape: (2, batch_size, hidden_size) for bidirectional
        h_n = h_n.view(2, batch_size, self.hidden_size)
        # 连接前向和后向
        last_hidden = torch.cat([h_n[0], h_n[1]], dim=1)

        # 全连接层
        x = F.relu(self.fc1(last_hidden))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        spectrum = self.fc_spectrum(x)

        return spectrum


class Transformer_DOA(nn.Module):
    """
    Transformer-based DOA估计网络
    使用自注意力机制
    """

    def __init__(self, num_antennas=8, num_sources=2, grid_size=181, d_model=256, nhead=8):
        super(Transformer_DOA, self).__init__()

        self.num_antennas = num_antennas
        self.num_sources = num_sources
        self.grid_size = grid_size
        self.d_model = d_model

        input_size = num_antennas * 2

        # 输入嵌入
        self.input_embedding = nn.Linear(input_size, d_model)

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                   dim_feedforward=d_model*4, dropout=0.1)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)

        # 全连接层
        self.fc1 = nn.Linear(d_model, 512)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(0.3)
        self.fc_spectrum = nn.Linear(256, grid_size)

    def forward(self, x):
        batch_size, num_snapshots, num_antennas, _ = x.shape
        x = x.view(batch_size, num_snapshots, -1)

        # 输入嵌入
        x = self.input_embedding(x)

        # Transformer需要 (seq_len, batch, features)
        x = x.permute(1, 0, 2)

        # Transformer编码
        x = self.transformer_encoder(x)

        # 使用平均池化
        x = x.mean(dim=0)

        # 全连接层
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        spectrum = self.fc_spectrum(x)

        return spectrum


def test_rnn_models():
    """测试RNN模型"""
    print("Testing RNN_DOA Model...")

    # 创建模型
    model = RNN_DOA(num_antennas=8, num_sources=2, grid_size=181)
    print(f"RNN Model parameters: {sum(p.numel() for p in model.parameters())}")

    # 测试输入
    batch_size = 4
    num_snapshots = 50
    x = torch.randn(batch_size, num_snapshots, 8, 2)

    # 前向传播
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")

    # 测试GRU模型
    print("\nTesting GRU_DOA Model...")
    gru_model = GRU_DOA(num_antennas=8, num_sources=2, grid_size=181)
    print(f"GRU Model parameters: {sum(p.numel() for p in gru_model.parameters())}")
    output = gru_model(x)
    print(f"GRU output shape: {output.shape}")

    # 测试Transformer模型
    print("\nTesting Transformer_DOA Model...")
    transformer_model = Transformer_DOA(num_antennas=8, num_sources=2, grid_size=181)
    print(f"Transformer Model parameters: {sum(p.numel() for p in transformer_model.parameters())}")
    output = transformer_model(x)
    print(f"Transformer output shape: {output.shape}")


if __name__ == "__main__":
    test_rnn_models()
