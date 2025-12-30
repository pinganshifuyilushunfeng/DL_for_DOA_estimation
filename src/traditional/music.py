"""
MUSIC (Multiple Signal Classification) Algorithm
基于子空间分解的高分辨率谱估计算法
"""

import numpy as np
from scipy import linalg


class MUSIC:
    """MUSIC算法实现"""

    def __init__(self, num_antennas=8, num_sources=2):
        """
        初始化MUSIC算法

        Args:
            num_antennas: 天线阵元数量
            num_sources: 信号源数量
        """
        self.num_antennas = num_antennas
        self.num_sources = num_sources

    def estimate_doa(self, received_signal, angles=None):
        """
        估计信号到达角度(DOA)

        Args:
            received_signal: 接收信号矩阵 (num_antennas, num_snapshots)
            angles: 搜索角度范围，默认为-90到90度

        Returns:
            spectrum: MUSIC谱
            angles: 对应的角度
            doa_estimates: 估计的DOA角度
        """
        if angles is None:
            angles = np.linspace(-90, 90, 361)

        # 计算协方差矩阵
        R = self._compute_covariance_matrix(received_signal)

        # 特征值分解
        eigenvalues, eigenvectors = linalg.eigh(R)

        # 按特征值降序排列
        idx = eigenvalues.argsort()[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # 噪声子空间
        noise_subspace = eigenvectors[:, self.num_sources:]

        # 计算MUSIC谱
        spectrum = self._compute_music_spectrum(noise_subspace, angles)

        # 找到谱峰作为DOA估计
        doa_estimates = self._find_peaks(spectrum, angles, self.num_sources)

        return spectrum, angles, doa_estimates

    def _compute_covariance_matrix(self, received_signal):
        """计算协方差矩阵"""
        num_snapshots = received_signal.shape[1]
        R = (received_signal @ received_signal.conj().T) / num_snapshots
        return R

    def _compute_music_spectrum(self, noise_subspace, angles):
        """计算MUSIC谱"""
        spectrum = np.zeros(len(angles))

        for i, angle in enumerate(angles):
            # 计算导向矢量
            a = self._steering_vector(angle)

            # MUSIC谱: 1 / (a^H * En * En^H * a)
            denominator = np.abs(a.conj().T @ noise_subspace @ noise_subspace.conj().T @ a)
            spectrum[i] = 1.0 / (denominator + 1e-10)

        # 归一化
        spectrum = 10 * np.log10(spectrum / np.max(spectrum) + 1e-10)

        return spectrum

    def _steering_vector(self, angle):
        """
        计算导向矢量（均匀线阵）

        Args:
            angle: 角度（度）

        Returns:
            导向矢量
        """
        angle_rad = np.deg2rad(angle)
        n = np.arange(self.num_antennas)
        # 与数据生成器保持一致：d=0.5λ, exp(+j*phase)
        # phase = 2π * d * n * sin(θ) / λ = 2π * 0.5 * n * sin(θ) = π * n * sin(θ)
        a = np.exp(1j * np.pi * n * np.sin(angle_rad))
        return a.reshape(-1, 1)

    def _find_peaks(self, spectrum, angles, num_peaks):
        """找到谱峰"""
        # 简单的峰值检测
        peaks = []
        for i in range(1, len(spectrum) - 1):
            if spectrum[i] > spectrum[i-1] and spectrum[i] > spectrum[i+1]:
                peaks.append((spectrum[i], angles[i]))

        # 按谱值排序，取前num_peaks个
        peaks.sort(reverse=True)
        doa_estimates = [angle for _, angle in peaks[:num_peaks]]

        return sorted(doa_estimates)


def test_music():
    """测试MUSIC算法"""
    print("Testing MUSIC Algorithm...")

    # 参数设置
    num_antennas = 8
    num_sources = 2
    num_snapshots = 100
    true_doas = [-30, 20]  # 真实DOA角度
    snr_db = 10

    # 生成测试信号
    angles = np.linspace(-90, 90, 361)
    received_signal = np.zeros((num_antennas, num_snapshots), dtype=complex)

    # 添加信号
    for doa in true_doas:
        angle_rad = np.deg2rad(doa)
        n = np.arange(num_antennas)
        steering = np.exp(-1j * np.pi * n * np.sin(angle_rad)).reshape(-1, 1)
        signal = np.random.randn(1, num_snapshots) + 1j * np.random.randn(1, num_snapshots)
        received_signal += steering @ signal

    # 添加噪声
    noise_power = 10 ** (-snr_db / 10)
    noise = np.sqrt(noise_power / 2) * (np.random.randn(num_antennas, num_snapshots) +
                                        1j * np.random.randn(num_antennas, num_snapshots))
    received_signal += noise

    # MUSIC算法估计
    music = MUSIC(num_antennas=num_antennas, num_sources=num_sources)
    spectrum, angles, doa_estimates = music.estimate_doa(received_signal, angles)

    print(f"True DOAs: {true_doas}")
    print(f"Estimated DOAs: {doa_estimates}")
    print(f"Estimation Error: {[abs(est - true) for est, true in zip(sorted(doa_estimates), sorted(true_doas))]}")

    return spectrum, angles, doa_estimates


if __name__ == "__main__":
    test_music()
