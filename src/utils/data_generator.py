"""
数据生成器
生成用于训练和测试的DOA估计数据
"""

import numpy as np
import torch
from torch.utils.data import Dataset
import os
import pickle


class DOADataGenerator:
    """DOA数据生成器"""

    def __init__(self, num_antennas=8, num_sources=2, num_snapshots=100):
        """
        初始化数据生成器

        Args:
            num_antennas: 天线阵元数量
            num_sources: 信号源数量
            num_snapshots: 快拍数量
        """
        self.num_antennas = num_antennas
        self.num_sources = num_sources
        self.num_snapshots = num_snapshots

    def generate_sample(self, doas, snr_db):
        """
        生成单个样本

        Args:
            doas: DOA角度列表（度）
            snr_db: 信噪比（dB）

        Returns:
            received_signal: 接收信号 (num_antennas, num_snapshots)
            covariance_matrix: 协方差矩阵 (num_antennas, num_antennas)
        """
        received_signal = np.zeros((self.num_antennas, self.num_snapshots), dtype=complex)

        # 生成信号
        for doa in doas:
            angle_rad = np.deg2rad(doa)
            n = np.arange(self.num_antennas)
            steering = np.exp(-1j * np.pi * n * np.sin(angle_rad)).reshape(-1, 1)

            # 随机信号
            signal = (np.random.randn(1, self.num_snapshots) +
                     1j * np.random.randn(1, self.num_snapshots))
            received_signal += steering @ signal

        # 添加噪声
        noise_power = 10 ** (-snr_db / 10)
        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(self.num_antennas, self.num_snapshots) +
            1j * np.random.randn(self.num_antennas, self.num_snapshots)
        )
        received_signal += noise

        # 计算协方差矩阵
        covariance_matrix = (received_signal @ received_signal.conj().T) / self.num_snapshots

        return received_signal, covariance_matrix

    def generate_dataset(self, num_samples, snr_range=(-10, 20), angle_range=(-60, 60),
                        min_angle_sep=10):
        """
        生成数据集

        Args:
            num_samples: 样本数量
            snr_range: SNR范围（dB）
            angle_range: 角度范围（度）
            min_angle_sep: 最小角度间隔（度）

        Returns:
            data: 数据字典
        """
        data = {
            'covariance_matrices': [],
            'received_signals': [],
            'doas': [],
            'snrs': [],
            'spectrums': []
        }

        print(f"Generating {num_samples} samples...")
        for i in range(num_samples):
            if (i + 1) % 1000 == 0:
                print(f"Generated {i + 1}/{num_samples} samples")

            # 随机生成DOA角度
            doas = self._generate_random_doas(angle_range, min_angle_sep)

            # 随机SNR
            snr_db = np.random.uniform(snr_range[0], snr_range[1])

            # 生成样本
            received_signal, covariance_matrix = self.generate_sample(doas, snr_db)

            # 生成谱标签（用于监督学习）
            spectrum = self._generate_spectrum_label(doas)

            data['covariance_matrices'].append(covariance_matrix)
            data['received_signals'].append(received_signal)
            data['doas'].append(doas)
            data['snrs'].append(snr_db)
            data['spectrums'].append(spectrum)

        # 转换为numpy数组
        data['covariance_matrices'] = np.array(data['covariance_matrices'])
        data['received_signals'] = np.array(data['received_signals'])
        data['doas'] = np.array(data['doas'])
        data['snrs'] = np.array(data['snrs'])
        data['spectrums'] = np.array(data['spectrums'])

        print(f"Dataset generation complete!")
        return data

    def _generate_random_doas(self, angle_range, min_angle_sep):
        """生成随机DOA角度，确保满足最小间隔"""
        max_attempts = 100
        for _ in range(max_attempts):
            doas = np.random.uniform(angle_range[0], angle_range[1], self.num_sources)
            doas = sorted(doas)

            # 检查最小间隔
            valid = True
            for i in range(len(doas) - 1):
                if doas[i + 1] - doas[i] < min_angle_sep:
                    valid = False
                    break

            if valid:
                return doas

        # 如果无法满足条件，返回等间隔角度
        span = angle_range[1] - angle_range[0]
        spacing = span / (self.num_sources + 1)
        return [angle_range[0] + spacing * (i + 1) for i in range(self.num_sources)]

    def _generate_spectrum_label(self, doas, grid_size=181):
        """
        生成谱标签（二元分类标签）

        Args:
            doas: DOA角度列表
            grid_size: 网格大小

        Returns:
            spectrum: 二元标签 (0或1)，1表示该角度有信号源
        """
        angles = np.linspace(-90, 90, grid_size)
        spectrum = np.zeros(grid_size)

        # 方法1: 硬标签 - 只在最近的grid点标记为1
        # for doa in doas:
        #     idx = np.argmin(np.abs(angles - doa))
        #     spectrum[idx] = 1.0

        # 方法2: 软标签 - 在DOA附近的几个点都标记（使用窄高斯）
        # 这样可以提供更多的梯度信息，帮助训练
        sigma = 2.0  # 较小的标准差，使标签更集中
        for doa in doas:
            gaussian = np.exp(-((angles - doa) ** 2) / (2 * sigma ** 2))
            spectrum = np.maximum(spectrum, gaussian)  # 使用maximum避免重叠区域过大

        return spectrum


class DOADataset(Dataset):
    """PyTorch Dataset for DOA estimation"""

    def __init__(self, data, data_type='covariance'):
        """
        初始化Dataset

        Args:
            data: 数据字典
            data_type: 数据类型 ('covariance' 或 'snapshot')
        """
        self.data = data
        self.data_type = data_type

    def __len__(self):
        return len(self.data['doas'])

    def __getitem__(self, idx):
        if self.data_type == 'covariance':
            # 协方差矩阵：分离实部和虚部
            cov = self.data['covariance_matrices'][idx]
            real = np.real(cov)
            imag = np.imag(cov)
            x = np.stack([real, imag], axis=0).astype(np.float32)
        else:
            # 快拍数据：分离实部和虚部
            snapshots = self.data['received_signals'][idx]
            real = np.real(snapshots)
            imag = np.imag(snapshots)
            x = np.stack([real, imag], axis=-1).astype(np.float32)
            x = np.transpose(x, (1, 0, 2))  # (num_snapshots, num_antennas, 2)

        # 谱标签
        spectrum = self.data['spectrums'][idx].astype(np.float32)

        # DOA标签
        doas = self.data['doas'][idx].astype(np.float32)

        return {
            'x': torch.from_numpy(x),
            'spectrum': torch.from_numpy(spectrum),
            'doas': torch.from_numpy(doas),
            'snr': self.data['snrs'][idx]
        }


def generate_training_data(config=None, save_dir='./data/processed'):
    """
    生成训练、验证和测试数据集

    Args:
        config: 配置字典（可选）。如果提供，将从配置中读取参数；否则使用默认值
        save_dir: 保存目录（如果config提供，将从config中读取）
    """
    # 如果提供了配置，从配置中读取参数
    if config is not None:
        dataset_cfg = config.get('dataset', {})
        num_antennas = dataset_cfg.get('num_antennas', 8)
        num_sources = dataset_cfg.get('num_sources', 2)
        num_snapshots = dataset_cfg.get('snapshots', 100)

        train_samples = dataset_cfg.get('train_samples', 10000)
        val_samples = dataset_cfg.get('val_samples', 2000)
        test_samples = dataset_cfg.get('test_samples', 2000)

        snr_range = tuple(dataset_cfg.get('snr', {}).get('train', {}).get('range', [-5, 20]))
        angle_range = tuple(dataset_cfg.get('doa_range', [-60, 60]))
        min_angle_sep = dataset_cfg.get('min_separation', 10)

        save_dir = dataset_cfg.get('save_dir', save_dir)
    else:
        # 使用默认值
        num_antennas = 8
        num_sources = 2
        num_snapshots = 100
        train_samples = 10000
        val_samples = 2000
        test_samples = 2000
        snr_range = (-5, 20)
        angle_range = (-60, 60)
        min_angle_sep = 10

    os.makedirs(save_dir, exist_ok=True)

    generator = DOADataGenerator(num_antennas=num_antennas, num_sources=num_sources, num_snapshots=num_snapshots)

    # 训练集
    print("\n=== Generating Training Set ===")
    train_data = generator.generate_dataset(
        num_samples=train_samples,
        snr_range=snr_range,
        angle_range=angle_range,
        min_angle_sep=min_angle_sep
    )
    with open(os.path.join(save_dir, 'train_data.pkl'), 'wb') as f:
        pickle.dump(train_data, f)

    # 验证集
    print("\n=== Generating Validation Set ===")
    val_data = generator.generate_dataset(
        num_samples=val_samples,
        snr_range=snr_range,
        angle_range=angle_range,
        min_angle_sep=min_angle_sep
    )
    with open(os.path.join(save_dir, 'val_data.pkl'), 'wb') as f:
        pickle.dump(val_data, f)

    # 测试集
    print("\n=== Generating Test Set ===")
    test_data = generator.generate_dataset(
        num_samples=test_samples,
        snr_range=snr_range,
        angle_range=angle_range,
        min_angle_sep=min_angle_sep
    )
    with open(os.path.join(save_dir, 'test_data.pkl'), 'wb') as f:
        pickle.dump(test_data, f)

    print(f"\nAll datasets saved to {save_dir}")


if __name__ == "__main__":
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description='Generate DOA training data')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to configuration file (optional)')
    parser.add_argument('--save_dir', type=str, default='./data/processed',
                       help='Save directory (overrides config)')

    args = parser.parse_args()

    # 如果提供了配置文件，加载它
    config = None
    if args.config:
        print(f"Loading configuration from {args.config}")
        with open(args.config, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

    generate_training_data(config=config, save_dir=args.save_dir)
