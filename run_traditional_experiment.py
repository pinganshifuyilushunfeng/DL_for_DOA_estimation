"""
运行传统算法实验
直接输出结果到终端
"""

import numpy as np
from src.traditional import MUSIC, ESPRIT, Bartlett, Capon
from src.utils.data_generator import DOADataGenerator
from src.utils.metrics import compute_all_metrics, print_metrics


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
    generator = DOADataGenerator(num_antennas=8, num_sources=2, num_snapshots=100)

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
        received_signal, _ = generator.generate_sample(true_doas, snr_db)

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
        metrics = compute_all_metrics(all_predictions[method_name], all_targets)
        print_metrics(metrics, f"{method_name} 算法性能")

    # 打印对比总结
    print("\n" + "="*80)
    print("性能对比总结".center(80))
    print("="*80)
    print(f"\n{'算法':<12} {'RMSE (°)':<12} {'MAE (°)':<12} {'成功率@5°':<15} {'分辨概率':<15}")
    print("-" * 80)

    for method_name in methods.keys():
        metrics = compute_all_metrics(all_predictions[method_name], all_targets)
        print(f"{method_name:<12} {metrics['RMSE']:<12.3f} {metrics['MAE']:<12.3f} "
              f"{metrics['Success_Rate_5deg']*100:<15.1f} {metrics['Resolution_Probability']*100:<15.1f}")

    print("="*80 + "\n")

    return all_predictions, all_targets


def run_snr_experiment():
    """运行不同SNR下的实验"""

    print("\n" + "="*80)
    print("不同SNR下的性能对比实验".center(80))
    print("="*80)

    snr_range = [-5, 0, 5, 10, 15, 20]
    num_samples = 100

    generator = DOADataGenerator(num_antennas=8, num_sources=2, num_snapshots=100)

    methods = {
        'MUSIC': MUSIC(num_antennas=8, num_sources=2),
        'ESPRIT': ESPRIT(num_antennas=8, num_sources=2),
        'Bartlett': Bartlett(num_antennas=8),
        'Capon': Capon(num_antennas=8)
    }

    results = {method: {'rmse': [], 'mae': []} for method in methods.keys()}

    for snr in snr_range:
        print(f"\n测试 SNR = {snr} dB (样本数: {num_samples})...")

        all_predictions = {method: [] for method in methods.keys()}
        all_targets = []

        for i in range(num_samples):
            # 生成随机DOA
            true_doas = sorted(np.random.uniform(-60, 60, 2))
            while abs(true_doas[1] - true_doas[0]) < 10:
                true_doas = sorted(np.random.uniform(-60, 60, 2))

            all_targets.append(true_doas)

            # 生成信号
            received_signal, _ = generator.generate_sample(true_doas, snr)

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
            metrics = compute_all_metrics(all_predictions[method_name], all_targets)
            results[method_name]['rmse'].append(metrics['RMSE'])
            results[method_name]['mae'].append(metrics['MAE'])
            print(f"  {method_name:<12} RMSE: {metrics['RMSE']:.3f}°, MAE: {metrics['MAE']:.3f}°")

    # 打印汇总表格
    print("\n" + "="*80)
    print("SNR性能对比汇总 (RMSE单位: 度)".center(80))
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

    print("="*80 + "\n")


if __name__ == "__main__":
    # 实验1: 基础性能测试 (SNR=10dB)
    run_experiment(num_samples=200, snr_db=10)

    # 实验2: SNR性能对比
    print("\n是否继续运行SNR对比实验? (需要更长时间)")
    print("直接运行: python3 run_traditional_experiment.py")

    # 取消注释下面这行来自动运行SNR实验
    # run_snr_experiment()
