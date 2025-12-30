"""
ESPRIT (Estimation of Signal Parameters via Rotational Invariance Techniques)
利用阵列旋转不变性进行DOA估计
"""

import numpy as np
from scipy import linalg


class ESPRIT:
    """ESPRIT算法实现"""

    def __init__(self, num_antennas=8, num_sources=2):
        """
        初始化ESPRIT算法

        Args:
            num_antennas: 天线阵元数量
            num_sources: 信号源数量
        """
        self.num_antennas = num_antennas
        self.num_sources = num_sources

    def estimate_doa(self, received_signal):
        """
        估计信号到达角度(DOA)

        Args:
            received_signal: 接收信号矩阵 (num_antennas, num_snapshots)

        Returns:
            doa_estimates: 估计的DOA角度列表
        """
        # 计算协方差矩阵
        R = self._compute_covariance_matrix(received_signal)

        # 特征值分解
        eigenvalues, eigenvectors = linalg.eigh(R)

        # 按特征值降序排列
        idx = eigenvalues.argsort()[::-1]
        eigenvectors = eigenvectors[:, idx]

        # 信号子空间
        signal_subspace = eigenvectors[:, :self.num_sources]

        # 分割子阵
        Es1 = signal_subspace[:-1, :]  # 前M-1个阵元
        Es2 = signal_subspace[1:, :]   # 后M-1个阵元

        # 计算旋转不变矩阵
        # Es2 = Es1 * Phi
        # Phi = (Es1^H * Es1)^-1 * Es1^H * Es2
        try:
            Phi = linalg.inv(Es1.conj().T @ Es1) @ (Es1.conj().T @ Es2)
        except linalg.LinAlgError:
            # 如果矩阵奇异，使用伪逆
            Phi = linalg.pinv(Es1.conj().T @ Es1) @ (Es1.conj().T @ Es2)

        # 计算Phi的特征值
        eigenvalues_phi = linalg.eigvals(Phi)

        # 从特征值计算DOA
        # 与数据生成器一致：eigenvalue = exp(+j * pi * sin(theta))
        # sin(theta) = angle(eigenvalue) / pi
        doa_estimates = []
        for eigenvalue in eigenvalues_phi:
            sin_theta = np.angle(eigenvalue) / np.pi
            # 确保在有效范围内
            if abs(sin_theta) <= 1:
                theta = np.arcsin(sin_theta)
                doa_estimates.append(np.rad2deg(theta))

        return sorted(doa_estimates)

    def _compute_covariance_matrix(self, received_signal):
        """计算协方差矩阵"""
        num_snapshots = received_signal.shape[1]
        R = (received_signal @ received_signal.conj().T) / num_snapshots
        return R


def test_esprit():
    """测试ESPRIT算法"""
    print("Testing ESPRIT Algorithm...")

    # 参数设置
    num_antennas = 8
    num_sources = 2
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

    # ESPRIT算法估计
    esprit = ESPRIT(num_antennas=num_antennas, num_sources=num_sources)
    doa_estimates = esprit.estimate_doa(received_signal)

    print(f"True DOAs: {true_doas}")
    print(f"Estimated DOAs: {doa_estimates}")
    print(f"Estimation Error: {[abs(est - true) for est, true in zip(sorted(doa_estimates), sorted(true_doas))]}")

    return doa_estimates


if __name__ == "__main__":
    test_esprit()
