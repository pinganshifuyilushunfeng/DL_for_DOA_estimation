"""
数据生成器 (Enhanced with SNR Diversity)
生成DOA估计的训练/验证/测试数据
特别强调SNR多样性，支持分层采样
"""

import numpy as np
import pickle
import os
from tqdm import tqdm


class DOADataGenerator:
    """DOA数据生成器 - 支持SNR多样性"""

    def __init__(self, config):
        self.config = config
        self.num_antennas = config['data']['num_antennas']
        self.num_sources = config['data']['num_sources']
        self.snapshots = config['data']['snapshots']
        self.wavelength = config['data']['wavelength']
        self.element_spacing = config['data']['element_spacing']
        self.doa_range = config['data']['doa_range']
        self.min_separation = config['data']['min_separation']
        self.snr_range = config['data']['snr_range']
        self.save_dir = config['data']['save_dir']

        # 测试集分层配置（如果配置中有的话）
        self.test_num_strata = config['data'].get('test_num_strata', 5)
        self.test_snr_range = config['data'].get('test_snr_range', self.snr_range)

        # 设置随机种子
        np.random.seed(config['system']['seed'])

    def steering_vector(self, angle):
        """
        生成导向矢量
        angle: DOA角度 (度)
        """
        angle_rad = np.deg2rad(angle)
        d = self.element_spacing * self.wavelength
        indices = np.arange(self.num_antennas)
        phase = 2 * np.pi * d * indices * np.sin(angle_rad) / self.wavelength
        return np.exp(1j * phase)

    def generate_sample(self, snr_db=None):
        """
        生成单个样本
        snr_db: 指定SNR (dB)，如果为None则随机生成
        """
        # 随机生成DOA角度（确保最小间隔）
        doas = []
        while len(doas) < self.num_sources:
            angle = np.random.uniform(*self.doa_range)

            if len(doas) == 0:
                doas.append(angle)
            else:
                # 检查与已有角度的最小间隔
                min_dist = min([abs(angle - existing) for existing in doas])
                if min_dist >= self.min_separation:
                    doas.append(angle)

        doas = sorted(doas)

        # SNR处理
        if snr_db is None:
            snr_db = np.random.uniform(*self.snr_range)
        snr_linear = 10 ** (snr_db / 10)

        # 生成导向矩阵
        A = np.array([self.steering_vector(doa) for doa in doas]).T

        # 生成信号
        s = (np.random.randn(self.num_sources, self.snapshots) +
             1j * np.random.randn(self.num_sources, self.snapshots)) / np.sqrt(2)

        # 生成噪声
        noise = (np.random.randn(self.num_antennas, self.snapshots) +
                 1j * np.random.randn(self.num_antennas, self.snapshots)) / np.sqrt(2)

        # 接收信号
        received_signal = A @ s + noise / np.sqrt(snr_linear)

        # 计算协方差矩阵
        R = received_signal @ received_signal.conj().T / self.snapshots

        # 生成真实的空间谱 (用于训练标签)
        angles = np.linspace(*self.doa_range, self.config['model']['grid_size'])
        spectrum = np.zeros(len(angles))

        # 为每个真实DOA创建高斯峰
        sigma = 2.0  # 峰的宽度
        for doa in doas:
            spectrum += np.exp(-((angles - doa) ** 2) / (2 * sigma ** 2))

        # 归一化
        spectrum = spectrum / np.max(spectrum)

        return {
            'received_signal': received_signal,
            'covariance_matrix': R,
            'doas': np.array(doas),
            'snr': snr_db,
            'spectrum': spectrum
        }

    def generate_stratified_samples(self, num_samples, snr_strata):
        """
        生成分层SNR采样的样本

        Args:
            num_samples: 总样本数
            snr_strata: SNR分层列表，例如 [[0,4], [4,8], [8,12], [12,16], [16,20]]

        Returns:
            样本列表
        """
        samples_per_stratum = num_samples // len(snr_strata)
        all_samples = []

        print(f"  📊 分层采样策略:")
        for i, (snr_low, snr_high) in enumerate(snr_strata):
            print(f"     层{i+1}: SNR [{snr_low}, {snr_high}] dB - {samples_per_stratum} 样本")

            # 在该层内均匀采样SNR
            for _ in range(samples_per_stratum):
                snr_db = np.random.uniform(snr_low, snr_high)
                sample = self.generate_sample(snr_db=snr_db)
                all_samples.append(sample)

        return all_samples

    def generate_dataset(self, split='train'):
        """
        生成数据集
        split: 'train', 'val', 'test'
        """
        # 确定样本数量
        num_samples = {
            'train': self.config['data']['train_samples'],
            'val': self.config['data']['val_samples'],
            'test': self.config['data']['test_samples']
        }[split]

        print(f"生成 {split} 数据集: {num_samples} 样本")

        # 测试集使用分层采样以强调SNR多样性
        if split == 'test':
            print(f"  🎯 测试集采用分层SNR采样")
            # 根据配置动态生成SNR分层
            snr_min, snr_max = self.test_snr_range
            num_strata = self.test_num_strata
            strata_width = (snr_max - snr_min) / num_strata
            snr_strata = [[snr_min + i * strata_width, snr_min + (i + 1) * strata_width]
                          for i in range(num_strata)]
            samples_list = self.generate_stratified_samples(num_samples, snr_strata)

            # 整理数据
            data = {
                'received_signals': [s['received_signal'] for s in samples_list],
                'covariance_matrices': [s['covariance_matrix'] for s in samples_list],
                'doas': [s['doas'] for s in samples_list],
                'snrs': [s['snr'] for s in samples_list],
                'spectrums': [s['spectrum'] for s in samples_list]
            }

        else:
            # 训练集和验证集使用均匀SNR采样
            print(f"  🎲 {split}集采用均匀SNR采样: [{self.snr_range[0]}, {self.snr_range[1]}] dB")
            data = {
                'received_signals': [],
                'covariance_matrices': [],
                'doas': [],
                'snrs': [],
                'spectrums': []
            }

            for _ in tqdm(range(num_samples), desc=f"生成{split}数据"):
                sample = self.generate_sample()
                data['received_signals'].append(sample['received_signal'])
                data['covariance_matrices'].append(sample['covariance_matrix'])
                data['doas'].append(sample['doas'])
                data['snrs'].append(sample['snr'])
                data['spectrums'].append(sample['spectrum'])

        # 转换为numpy数组
        data['received_signals'] = np.array(data['received_signals'])
        data['covariance_matrices'] = np.array(data['covariance_matrices'])
        data['doas'] = np.array(data['doas'])
        data['snrs'] = np.array(data['snrs'])
        data['spectrums'] = np.array(data['spectrums'])

        # 打印SNR统计信息
        print(f"\n  📈 SNR统计:")
        print(f"     最小: {data['snrs'].min():.2f} dB")
        print(f"     最大: {data['snrs'].max():.2f} dB")
        print(f"     平均: {data['snrs'].mean():.2f} dB")
        print(f"     标准差: {data['snrs'].std():.2f} dB")

        # 如果是测试集，显示每层的统计
        if split == 'test':
            print(f"\n  📊 测试集SNR分布:")
            # 使用之前生成的分层
            snr_min, snr_max = self.test_snr_range
            num_strata = self.test_num_strata
            strata_width = (snr_max - snr_min) / num_strata
            snr_strata = [[snr_min + i * strata_width, snr_min + (i + 1) * strata_width]
                          for i in range(num_strata)]
            for i, (snr_low, snr_high) in enumerate(snr_strata):
                mask = (data['snrs'] >= snr_low) & (data['snrs'] < snr_high)
                count = np.sum(mask)
                avg_snr = data['snrs'][mask].mean() if count > 0 else 0
                print(f"     层{i+1} [{snr_low:>5.1f}, {snr_high:>5.1f}] dB: {count:>4} 样本 (平均SNR: {avg_snr:.2f} dB)")

        # 保存
        os.makedirs(self.save_dir, exist_ok=True)
        filename = os.path.join(self.save_dir, f'{split}_data.pkl')

        with open(filename, 'wb') as f:
            pickle.dump(data, f)

        print(f"\n✓ 保存到: {filename}")
        print(f"  - 接收信号: {data['received_signals'].shape}")
        print(f"  - 协方差矩阵: {data['covariance_matrices'].shape}")
        print(f"  - DOA标签: {data['doas'].shape}")
        print(f"  - SNR: {data['snrs'].shape}")

        return data


if __name__ == "__main__":
    # 测试
    import yaml

    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    generator = DOADataGenerator(config)

    print("=" * 80)
    print("测试数据生成器 - SNR多样性")
    print("=" * 80)

    print("\n[1] 测试生成单个样本...")
    sample = generator.generate_sample()
    print(f"  DOA: {sample['doas']}")
    print(f"  SNR: {sample['snr']:.2f} dB")
    print(f"  接收信号形状: {sample['received_signal'].shape}")
    print(f"  协方差矩阵形状: {sample['covariance_matrix'].shape}")
    print(f"  谱形状: {sample['spectrum'].shape}")

    print("\n[2] 测试指定SNR生成...")
    sample_low_snr = generator.generate_sample(snr_db=5.0)
    print(f"  指定SNR: 5.0 dB, 实际: {sample_low_snr['snr']:.2f} dB")

    print("\n[3] 测试分层采样...")
    snr_strata = [[0, 4], [4, 8], [8, 12], [12, 16], [16, 20]]
    stratified_samples = generator.generate_stratified_samples(100, snr_strata)
    snrs = [s['snr'] for s in stratified_samples]
    print(f"  生成样本数: {len(stratified_samples)}")
    print(f"  SNR范围: [{min(snrs):.2f}, {max(snrs):.2f}] dB")

    print("\n✅ 测试完成!")
