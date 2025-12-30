"""
Capon (Minimum Variance Distortionless Response, MVDR) Algorithm
最小方差无失真响应算法
"""

import numpy as np
from scipy import linalg


class Capon:
    """Capon (MVDR) 算法实现"""

    def __init__(self, num_antennas=8):
        """
        初始化Capon算法

        Args:
            num_antennas: 天线阵元数量
        """
        self.num_antennas = num_antennas

    def estimate_doa(self, received_signal, angles=None):
        """
        估计信号到达角度(DOA)

        Args:
            received_signal: 接收信号矩阵 (num_antennas, num_snapshots)
            angles: 搜索角度范围，默认为-90到90度

        Returns:
            spectrum: Capon谱
            angles: 对应的角度
            doa_estimates: 估计的DOA角度
        """
        if angles is None:
            angles = np.linspace(-90, 90, 361)

        # 计算协方差矩阵
        R = self._compute_covariance_matrix(received_signal)

        # 添加对角加载以提高数值稳定性
        diagonal_loading = 1e-6 * np.eye(self.num_antennas)
        R = R + diagonal_loading

        # 计算协方差矩阵的逆
        try:
            R_inv = linalg.inv(R)
        except linalg.LinAlgError:
            R_inv = linalg.pinv(R)

        # 计算Capon谱
        spectrum = self._compute_capon_spectrum(R_inv, angles)

        # 找到谱峰作为DOA估计
        doa_estimates = self._find_peaks(spectrum, angles, num_peaks=2)

        return spectrum, angles, doa_estimates

    def _compute_covariance_matrix(self, received_signal):
        """计算协方差矩阵"""
        num_snapshots = received_signal.shape[1]
        R = (received_signal @ received_signal.conj().T) / num_snapshots
        return R

    def _compute_capon_spectrum(self, R_inv, angles):
        """计算Capon谱"""
        spectrum = np.zeros(len(angles))

        for i, angle in enumerate(angles):
            # 计算导向矢量
            a = self._steering_vector(angle)

            # Capon谱: P(theta) = 1 / (a^H * R^-1 * a)
            denominator = np.real(a.conj().T @ R_inv @ a)[0, 0]
            spectrum[i] = 1.0 / (denominator + 1e-10)

        # 归一化（dB）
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
        # 与数据生成器保持一致：exp(+j*phase)
        a = np.exp(1j * np.pi * n * np.sin(angle_rad))
        return a.reshape(-1, 1)

    def _find_peaks(self, spectrum, angles, num_peaks):
        """找到谱峰"""
        peaks = []
        for i in range(1, len(spectrum) - 1):
            if spectrum[i] > spectrum[i-1] and spectrum[i] > spectrum[i+1]:
                peaks.append((spectrum[i], angles[i]))

        # 按谱值排序，取前num_peaks个
        peaks.sort(reverse=True)
        doa_estimates = [angle for _, angle in peaks[:num_peaks]]

        return sorted(doa_estimates)


def test_capon():
    """测试Capon算法"""
    print("Testing Capon Algorithm...")

    # 参数设置
    num_antennas = 8
    num_snapshots = 100
    true_doas = [-30, 20]  # 真实DOA角度
    snr_db = 10

    # 生成测试信号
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

    # Capon算法估计
    capon = Capon(num_antennas=num_antennas)
    spectrum, angles, doa_estimates = capon.estimate_doa(received_signal)

    print(f"True DOAs: {true_doas}")
    print(f"Estimated DOAs: {doa_estimates}")
    print(f"Estimation Error: {[abs(est - true) for est, true in zip(sorted(doa_estimates), sorted(true_doas))]}")

    return spectrum, angles, doa_estimates


if __name__ == "__main__":
    test_capon()
