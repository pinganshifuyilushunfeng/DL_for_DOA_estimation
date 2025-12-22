"""
对比分析脚本
生成详细的对比分析图表和报告
"""

import os
import argparse
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from src.traditional import MUSIC, ESPRIT, Bartlett, Capon
from src.utils import (plot_multiple_spectrums, plot_error_vs_snr,
                      plot_metrics_comparison, plot_2d_doa_scatter)
from src.utils.data_generator import DOADataGenerator


def compare_snr_performance(snr_range=np.arange(-10, 21, 5), num_samples=200):
    """
    对比不同SNR下的性能

    Args:
        snr_range: SNR范围
        num_samples: 每个SNR的样本数

    Returns:
        results: 结果字典
    """
    print("\n=== Comparing SNR Performance ===")

    generator = DOADataGenerator(num_antennas=8, num_sources=2, num_snapshots=100)

    methods = {
        'MUSIC': MUSIC(num_antennas=8, num_sources=2),
        'ESPRIT': ESPRIT(num_antennas=8, num_sources=2),
        'Bartlett': Bartlett(num_antennas=8),
        'Capon': Capon(num_antennas=8)
    }

    results = {method: {'rmse': [], 'mae': []} for method in methods.keys()}

    for snr in snr_range:
        print(f"\nTesting SNR = {snr} dB...")
        errors = {method: [] for method in methods.keys()}

        for _ in range(num_samples):
            # 生成测试样本
            true_doas = sorted(np.random.uniform(-60, 60, 2))
            while abs(true_doas[1] - true_doas[0]) < 10:
                true_doas = sorted(np.random.uniform(-60, 60, 2))

            received_signal, _ = generator.generate_sample(true_doas, snr)

            # 测试每个方法
            for method_name, algorithm in methods.items():
                try:
                    if method_name == 'ESPRIT':
                        pred_doas = algorithm.estimate_doa(received_signal)
                    else:
                        _, _, pred_doas = algorithm.estimate_doa(received_signal)

                    # 计算误差
                    if len(pred_doas) == len(true_doas):
                        error = np.mean(np.abs(np.sort(pred_doas) - np.sort(true_doas)))
                        errors[method_name].append(error)
                except Exception as e:
                    # 如果算法失败，记录一个大的误差
                    errors[method_name].append(90.0)

        # 计算平均RMSE和MAE
        for method_name in methods.keys():
            if errors[method_name]:
                results[method_name]['rmse'].append(np.sqrt(np.mean(np.array(errors[method_name])**2)))
                results[method_name]['mae'].append(np.mean(errors[method_name]))
            else:
                results[method_name]['rmse'].append(90.0)
                results[method_name]['mae'].append(90.0)

    return snr_range, results


def compare_snapshot_performance(snapshot_range=np.array([10, 20, 50, 100, 200, 500]),
                                 num_samples=200, snr_db=10):
    """
    对比不同快拍数下的性能

    Args:
        snapshot_range: 快拍数范围
        num_samples: 每个快拍数的样本数
        snr_db: 固定SNR

    Returns:
        results: 结果字典
    """
    print("\n=== Comparing Snapshot Performance ===")

    methods = {
        'MUSIC': MUSIC(num_antennas=8, num_sources=2),
        'ESPRIT': ESPRIT(num_antennas=8, num_sources=2),
        'Bartlett': Bartlett(num_antennas=8),
        'Capon': Capon(num_antennas=8)
    }

    results = {method: {'rmse': [], 'mae': []} for method in methods.keys()}

    for num_snapshots in snapshot_range:
        print(f"\nTesting {num_snapshots} snapshots...")
        generator = DOADataGenerator(num_antennas=8, num_sources=2, num_snapshots=int(num_snapshots))
        errors = {method: [] for method in methods.keys()}

        for _ in range(num_samples):
            # 生成测试样本
            true_doas = sorted(np.random.uniform(-60, 60, 2))
            while abs(true_doas[1] - true_doas[0]) < 10:
                true_doas = sorted(np.random.uniform(-60, 60, 2))

            received_signal, _ = generator.generate_sample(true_doas, snr_db)

            # 测试每个方法
            for method_name, algorithm in methods.items():
                try:
                    if method_name == 'ESPRIT':
                        pred_doas = algorithm.estimate_doa(received_signal)
                    else:
                        _, _, pred_doas = algorithm.estimate_doa(received_signal)

                    # 计算误差
                    if len(pred_doas) == len(true_doas):
                        error = np.mean(np.abs(np.sort(pred_doas) - np.sort(true_doas)))
                        errors[method_name].append(error)
                except Exception as e:
                    errors[method_name].append(90.0)

        # 计算平均RMSE和MAE
        for method_name in methods.keys():
            if errors[method_name]:
                results[method_name]['rmse'].append(np.sqrt(np.mean(np.array(errors[method_name])**2)))
                results[method_name]['mae'].append(np.mean(errors[method_name]))
            else:
                results[method_name]['rmse'].append(90.0)
                results[method_name]['mae'].append(90.0)

    return snapshot_range, results


def generate_comparison_report(output_path='./results/comparison_report.pdf'):
    """生成完整的对比分析报告"""
    print("\n=== Generating Comparison Report ===")

    with PdfPages(output_path) as pdf:
        # 1. SNR性能对比
        print("Generating SNR comparison...")
        snr_range, snr_results = compare_snr_performance()

        # 绘制RMSE vs SNR
        plt.figure(figsize=(10, 6))
        rmse_dict = {method: snr_results[method]['rmse'] for method in snr_results.keys()}
        for method, rmse in rmse_dict.items():
            plt.plot(snr_range, rmse, marker='o', linewidth=2, markersize=8, label=method)

        plt.xlabel('SNR (dB)', fontsize=12)
        plt.ylabel('RMSE (degrees)', fontsize=12)
        plt.title('RMSE vs SNR Comparison', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)
        plt.tight_layout()
        pdf.savefig()
        plt.close()

        # 绘制MAE vs SNR
        plt.figure(figsize=(10, 6))
        mae_dict = {method: snr_results[method]['mae'] for method in snr_results.keys()}
        for method, mae in mae_dict.items():
            plt.plot(snr_range, mae, marker='s', linewidth=2, markersize=8, label=method)

        plt.xlabel('SNR (dB)', fontsize=12)
        plt.ylabel('MAE (degrees)', fontsize=12)
        plt.title('MAE vs SNR Comparison', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)
        plt.tight_layout()
        pdf.savefig()
        plt.close()

        # 2. 快拍数性能对比
        print("Generating snapshot comparison...")
        snapshot_range, snapshot_results = compare_snapshot_performance()

        # 绘制RMSE vs Snapshots
        plt.figure(figsize=(10, 6))
        rmse_dict = {method: snapshot_results[method]['rmse'] for method in snapshot_results.keys()}
        for method, rmse in rmse_dict.items():
            plt.plot(snapshot_range, rmse, marker='o', linewidth=2, markersize=8, label=method)

        plt.xlabel('Number of Snapshots', fontsize=12)
        plt.ylabel('RMSE (degrees)', fontsize=12)
        plt.title('RMSE vs Snapshots Comparison', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)
        plt.xscale('log')
        plt.tight_layout()
        pdf.savefig()
        plt.close()

        # 3. 示例谱对比
        print("Generating spectrum examples...")
        generator = DOADataGenerator(num_antennas=8, num_sources=2, num_snapshots=100)
        true_doas = [-30, 20]
        received_signal, _ = generator.generate_sample(true_doas, snr_db=10)

        methods = {
            'MUSIC': MUSIC(num_antennas=8, num_sources=2),
            'Bartlett': Bartlett(num_antennas=8),
            'Capon': Capon(num_antennas=8)
        }

        angles = np.linspace(-90, 90, 361)
        spectrums_dict = {}

        for method_name, algorithm in methods.items():
            spectrum, _, _ = algorithm.estimate_doa(received_signal, angles)
            spectrums_dict[method_name] = spectrum

        # 绘制谱对比
        plt.figure(figsize=(12, 7))
        colors = ['b', 'r', 'g']
        linestyles = ['-', '--', '-.']

        for i, (method, spectrum) in enumerate(spectrums_dict.items()):
            plt.plot(angles, spectrum, color=colors[i], linestyle=linestyles[i],
                    linewidth=2, label=method)

        for doa in true_doas:
            plt.axvline(x=doa, color='k', linestyle='--', linewidth=1.5, alpha=0.7)

        plt.xlabel('Angle (degrees)', fontsize=12)
        plt.ylabel('Normalized Spectrum (dB)', fontsize=12)
        plt.title(f'Spectrum Comparison (SNR=10dB, True DOAs={true_doas})', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)
        plt.tight_layout()
        pdf.savefig()
        plt.close()

    print(f"\n✓ Comparison report saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Compare DOA estimation methods')
    parser.add_argument('--output', type=str, default='./results/comparison_report.pdf',
                       help='Output PDF path')
    parser.add_argument('--metrics_file', type=str, default='./results/metrics/evaluation_results.pkl',
                       help='Evaluation metrics file (optional)')

    args = parser.parse_args()

    # 创建输出目录
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # 生成对比报告
    generate_comparison_report(args.output)

    # 如果有评估结果，也打印出来
    if os.path.exists(args.metrics_file):
        print("\n=== Loading Evaluation Results ===")
        with open(args.metrics_file, 'rb') as f:
            results = pickle.load(f)

        print("\n" + "="*70)
        print("DETAILED METRICS".center(70))
        print("="*70)

        for method, data in results.items():
            metrics = data['metrics']
            print(f"\n{method}")
            print("-" * 70)
            for key, value in metrics.items():
                if 'Rate' in key or 'Probability' in key or 'Similarity' in key:
                    print(f"  {key:<30s}: {value*100:6.2f}%")
                else:
                    print(f"  {key:<30s}: {value:6.3f}°")

        print("="*70)


if __name__ == "__main__":
    main()
