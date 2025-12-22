"""
运行传统算法实验（独立版本，不依赖深度学习库）
直接输出结果到终端
"""

import numpy as np
import sys
sys.path.insert(0, '.')

from src.traditional import MUSIC, ESPRIT, Bartlett, Capon


class SimpleDataGenerator:
    """简单的数据生成器"""

    def __init__(self, num_antennas=8, num_sources=2, num_snapshots=100):
        self.num_antennas = num_antennas
        self.num_sources = num_sources
        self.num_snapshots = num_snapshots

    def generate_sample(self, doas, snr_db):
        """生成单个样本"""
        received_signal = np.zeros((self.num_antennas, self.num_snapshots), dtype=complex)

        # 生成信号
        for doa in doas:
            angle_rad = np.deg2rad(doa)
            n = np.arange(self.num_antennas)
            steering = np.exp(-1j * np.pi * n * np.sin(angle_rad)).reshape(-1, 1)
            signal = np.random.randn(1, self.num_snapshots) + 1j * np.random.randn(1, self.num_snapshots)
            received_signal += steering @ signal

        # 添加噪声
        noise_power = 10 ** (-snr_db / 10)
        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(self.num_antennas, self.num_snapshots) +
            1j * np.random.randn(self.num_antennas, self.num_snapshots)
        )
        received_signal += noise

        return received_signal


def compute_rmse(predictions, targets):
    """计算RMSE"""
    errors = []
    for pred, target in zip(predictions, targets):
        pred = sorted(pred)
        target = sorted(target)
        error = np.mean((np.array(pred) - np.array(target)) ** 2)
        errors.append(error)
    return np.sqrt(np.mean(errors))


def compute_mae(predictions, targets):
    """计算MAE"""
    errors = []
    for pred, target in zip(predictions, targets):
        pred = sorted(pred)
        target = sorted(target)
        error = np.mean(np.abs(np.array(pred) - np.array(target)))
        errors.append(error)
    return np.mean(errors)


def compute_success_rate(predictions, targets, threshold=5.0):
    """计算成功率"""
    success = 0
    for pred, target in zip(predictions, targets):
        pred = sorted(pred)
        target = sorted(target)
        max_error = np.max(np.abs(np.array(pred) - np.array(target)))
        if max_error < threshold:
            success += 1
    return success / len(predictions)


def run_experiment(num_samples=200, snr_db=10):
    """运行基础实验"""

    print("\n" + "="*80)
    print("传统DOA估计算法对比实验".center(80))
    print("="*80)

    print(f"\n实验参数：")
    print(f"  阵元数量: 8")
    print(f"  信号源数量: 2")
    print(f"  快拍数: 100")
    print(f"  测试样本数: {num_samples}")
    print(f"  信噪比: {snr_db} dB")
    print(f"  DOA范围: -60° ~ 60°")
    print(f"  最小角度间隔: 10°")

    # 初始化
    generator = SimpleDataGenerator(num_antennas=8, num_sources=2, num_snapshots=100)

    methods = {
        'MUSIC': MUSIC(num_antennas=8, num_sources=2),
        'ESPRIT': ESPRIT(num_antennas=8, num_sources=2),
        'Bartlett': Bartlett(num_antennas=8),
        'Capon': Capon(num_antennas=8)
    }

    # 存储结果
    all_predictions = {method: [] for method in methods.keys()}
    all_targets = []

    print(f"\n开始测试...")
    print("-" * 80)

    # 运行测试
    for i in range(num_samples):
        if (i + 1) % 50 == 0:
            print(f"  进度: {i+1}/{num_samples} 样本")

        # 生成随机DOA
        true_doas = sorted(np.random.uniform(-60, 60, 2))
        while abs(true_doas[1] - true_doas[0]) < 10:
            true_doas = sorted(np.random.uniform(-60, 60, 2))

        all_targets.append(true_doas)

        # 生成信号
        received_signal = generator.generate_sample(true_doas, snr_db)

        # 测试每个方法
        for method_name, algorithm in methods.items():
            try:
                if method_name == 'ESPRIT':
                    pred_doas = algorithm.estimate_doa(received_signal)
                else:
                    _, _, pred_doas = algorithm.estimate_doa(received_signal)

                # 确保有2个估计值
                if len(pred_doas) < 2:
                    pred_doas = list(pred_doas) + [0] * (2 - len(pred_doas))
                elif len(pred_doas) > 2:
                    pred_doas = pred_doas[:2]

                all_predictions[method_name].append(sorted(pred_doas))
            except Exception as e:
                # 如果失败，使用[0, 0]作为占位
                all_predictions[method_name].append([0, 0])

    print(f"  完成: {num_samples}/{num_samples} 样本")
    print("-" * 80)

    # 计算和打印指标
    print("\n" + "="*80)
    print("实验结果".center(80))
    print("="*80)

    for method_name in methods.keys():
        rmse = compute_rmse(all_predictions[method_name], all_targets)
        mae = compute_mae(all_predictions[method_name], all_targets)
        sr5 = compute_success_rate(all_predictions[method_name], all_targets, 5.0)
        sr3 = compute_success_rate(all_predictions[method_name], all_targets, 3.0)
        sr1 = compute_success_rate(all_predictions[method_name], all_targets, 1.0)

        print(f"\n{method_name} 算法性能")
        print("-" * 50)
        print(f"  RMSE:              {rmse:.3f}°")
        print(f"  MAE:               {mae:.3f}°")
        print(f"  成功率 @5°:        {sr5*100:.1f}%")
        print(f"  成功率 @3°:        {sr3*100:.1f}%")
        print(f"  成功率 @1°:        {sr1*100:.1f}%")

    # 打印对比总结
    print("\n" + "="*80)
    print("性能对比总结".center(80))
    print("="*80)
    print(f"\n{'算法':<12} {'RMSE (°)':<12} {'MAE (°)':<12} {'成功率@5°':<15} {'成功率@3°':<15}")
    print("-" * 80)

    for method_name in methods.keys():
        rmse = compute_rmse(all_predictions[method_name], all_targets)
        mae = compute_mae(all_predictions[method_name], all_targets)
        sr5 = compute_success_rate(all_predictions[method_name], all_targets, 5.0)
        sr3 = compute_success_rate(all_predictions[method_name], all_targets, 3.0)
        print(f"{method_name:<12} {rmse:<12.3f} {mae:<12.3f} "
              f"{sr5*100:<15.1f} {sr3*100:<15.1f}")

    print("="*80 + "\n")

    return all_predictions, all_targets


def run_snr_experiment():
    """运行不同SNR下的实验"""

    print("\n" + "="*80)
    print("不同SNR下的性能对比实验".center(80))
    print("="*80)

    snr_range = [-5, 0, 5, 10, 15, 20]
    num_samples = 100

    generator = SimpleDataGenerator(num_antennas=8, num_sources=2, num_snapshots=100)

    methods = {
        'MUSIC': MUSIC(num_antennas=8, num_sources=2),
        'ESPRIT': ESPRIT(num_antennas=8, num_sources=2),
        'Bartlett': Bartlett(num_antennas=8),
        'Capon': Capon(num_antennas=8)
    }

    results = {method: {'rmse': [], 'mae': []} for method in methods.keys()}

    for snr in snr_range:
        print(f"\n测试 SNR = {snr:>3} dB (样本数: {num_samples})...")

        all_predictions = {method: [] for method in methods.keys()}
        all_targets = []

        for i in range(num_samples):
            # 生成随机DOA
            true_doas = sorted(np.random.uniform(-60, 60, 2))
            while abs(true_doas[1] - true_doas[0]) < 10:
                true_doas = sorted(np.random.uniform(-60, 60, 2))

            all_targets.append(true_doas)

            # 生成信号
            received_signal = generator.generate_sample(true_doas, snr)

            # 测试每个方法
            for method_name, algorithm in methods.items():
                try:
                    if method_name == 'ESPRIT':
                        pred_doas = algorithm.estimate_doa(received_signal)
                    else:
                        _, _, pred_doas = algorithm.estimate_doa(received_signal)

                    if len(pred_doas) < 2:
                        pred_doas = list(pred_doas) + [0] * (2 - len(pred_doas))
                    elif len(pred_doas) > 2:
                        pred_doas = pred_doas[:2]

                    all_predictions[method_name].append(sorted(pred_doas))
                except:
                    all_predictions[method_name].append([0, 0])

        # 计算指标
        for method_name in methods.keys():
            rmse = compute_rmse(all_predictions[method_name], all_targets)
            mae = compute_mae(all_predictions[method_name], all_targets)
            results[method_name]['rmse'].append(rmse)
            results[method_name]['mae'].append(mae)
            print(f"  {method_name:<12} RMSE: {rmse:>6.3f}°, MAE: {mae:>6.3f}°")

    # 打印汇总表格
    print("\n" + "="*80)
    print("SNR性能对比汇总 - RMSE (单位: 度)".center(80))
    print("="*80)
    print(f"\n{'算法':<12}", end='')
    for snr in snr_range:
        print(f"{snr:>8}dB", end='')
    print()
    print("-" * 80)

    for method_name in methods.keys():
        print(f"{method_name:<12}", end='')
        for rmse in results[method_name]['rmse']:
            print(f"{rmse:>10.3f}", end='')
        print()

    print("\n" + "="*80)
    print("SNR性能对比汇总 - MAE (单位: 度)".center(80))
    print("="*80)
    print(f"\n{'算法':<12}", end='')
    for snr in snr_range:
        print(f"{snr:>8}dB", end='')
    print()
    print("-" * 80)

    for method_name in methods.keys():
        print(f"{method_name:<12}", end='')
        for mae in results[method_name]['mae']:
            print(f"{mae:>10.3f}", end='')
        print()

    print("="*80 + "\n")

    return results


if __name__ == "__main__":
    # 实验1: 基础性能测试 (SNR=10dB)
    print("\n" + "█"*80)
    print("实验1: 基础性能测试 (SNR=10dB)".center(80))
    print("█"*80)
    run_experiment(num_samples=200, snr_db=10)

    # 实验2: SNR性能对比
    print("\n" + "█"*80)
    print("实验2: 不同SNR性能对比".center(80))
    print("█"*80)
    results = run_snr_experiment()

    # 保存结果
    print("\n保存实验结果...")
    np.savez('results/traditional_experiment_results.npz', **{k: v for k, v in results.items()})
    print("✓ 结果已保存到: results/traditional_experiment_results.npz")

    print("\n" + "█"*80)
    print("实验完成！".center(80))
    print("█"*80 + "\n")
