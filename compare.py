"""
对比分析脚本
生成详细的对比分析图表和报告
"""

import os
import argparse
import pickle
import yaml
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from src.traditional import MUSIC, ESPRIT, Bartlett, Capon
from src.utils import plot_multiple_spectrums, plot_error_vs_snr, plot_metrics_comparison
from src.utils.data_generator import DOADataGenerator


def compare_snr_performance(config, snr_range=None, num_samples=None):
    """
    对比不同SNR下的性能

    Args:
        config: 配置字典
        snr_range: SNR范围（如果为None则从配置读取）
        num_samples: 每个SNR的样本数（如果为None则从配置读取）

    Returns:
        results: 结果字典
    """
    print("\n=== Comparing SNR Performance ===")

    # 从配置读取参数
    dataset_cfg = config['dataset']
    comparison_cfg = config['comparison']
    perf_test_cfg = comparison_cfg.get('performance_test', {})

    if snr_range is None:
        snr_range_params = perf_test_cfg.get('snr_test_range', [-10, 20, 5])
        snr_range = np.arange(snr_range_params[0], snr_range_params[1] + 1, snr_range_params[2])
    if num_samples is None:
        num_samples = perf_test_cfg.get('num_test_samples', 200)

    num_antennas = dataset_cfg['num_antennas']
    num_sources = dataset_cfg['num_sources']
    num_snapshots = dataset_cfg['snapshots']
    doa_range = dataset_cfg['doa_range']
    min_separation = dataset_cfg['min_separation']

    # 创建简化的生成器配置
    generator_cfg = {
        'num_antennas': num_antennas,
        'num_sources': num_sources,
        'num_snapshots': num_snapshots,
        'wavelength': dataset_cfg['wavelength'],
        'element_spacing': dataset_cfg['element_spacing']
    }

    generator = DOADataGenerator(generator_cfg)

    # 从配置创建算法实例
    methods = {}
    for algo in comparison_cfg['traditional']:
        if algo['enabled']:
            name = algo['name']
            if name == 'MUSIC':
                methods[name] = MUSIC(num_antennas=num_antennas, num_sources=num_sources)
            elif name == 'ESPRIT':
                methods[name] = ESPRIT(num_antennas=num_antennas, num_sources=num_sources)
            elif name == 'Bartlett':
                methods[name] = Bartlett(num_antennas=num_antennas)
            elif name == 'Capon':
                methods[name] = Capon(num_antennas=num_antennas)

    results = {method: {'rmse': [], 'mae': []} for method in methods.keys()}

    for snr in snr_range:
        print(f"\nTesting SNR = {snr} dB...")
        errors = {method: [] for method in methods.keys()}

        for _ in range(num_samples):
            # 生成测试样本
            true_doas = sorted(np.random.uniform(doa_range[0], doa_range[1], num_sources))
            while len(true_doas) > 1 and min([abs(true_doas[i+1] - true_doas[i]) for i in range(len(true_doas)-1)]) < min_separation:
                true_doas = sorted(np.random.uniform(doa_range[0], doa_range[1], num_sources))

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


def compare_snapshot_performance(config, snapshot_range=None, num_samples=None, snr_db=None):
    """
    对比不同快拍数下的性能

    Args:
        config: 配置字典
        snapshot_range: 快拍数范围（如果为None则从配置读取）
        num_samples: 每个快拍数的样本数（如果为None则从配置读取）
        snr_db: 固定SNR（如果为None则从配置读取）

    Returns:
        results: 结果字典
    """
    print("\n=== Comparing Snapshot Performance ===")

    # 从配置读取参数
    dataset_cfg = config['dataset']
    comparison_cfg = config['comparison']
    perf_test_cfg = comparison_cfg.get('performance_test', {})

    if snapshot_range is None:
        snapshot_range = np.array(perf_test_cfg.get('snapshot_test_range', [10, 20, 50, 100, 200, 500]))
    if num_samples is None:
        num_samples = perf_test_cfg.get('num_test_samples', 200)
    if snr_db is None:
        snr_db = perf_test_cfg.get('fixed_snr_for_snapshot_test', 10)

    num_antennas = dataset_cfg['num_antennas']
    num_sources = dataset_cfg['num_sources']
    doa_range = dataset_cfg['doa_range']
    min_separation = dataset_cfg['min_separation']

    # 从配置创建算法实例
    methods = {}
    for algo in comparison_cfg['traditional']:
        if algo['enabled']:
            name = algo['name']
            if name == 'MUSIC':
                methods[name] = MUSIC(num_antennas=num_antennas, num_sources=num_sources)
            elif name == 'ESPRIT':
                methods[name] = ESPRIT(num_antennas=num_antennas, num_sources=num_sources)
            elif name == 'Bartlett':
                methods[name] = Bartlett(num_antennas=num_antennas)
            elif name == 'Capon':
                methods[name] = Capon(num_antennas=num_antennas)

    results = {method: {'rmse': [], 'mae': []} for method in methods.keys()}

    for num_snapshots in snapshot_range:
        print(f"\nTesting {num_snapshots} snapshots...")
        generator = DOADataGenerator(num_antennas=num_antennas, num_sources=num_sources, num_snapshots=int(num_snapshots))
        errors = {method: [] for method in methods.keys()}

        for _ in range(num_samples):
            # 生成测试样本
            true_doas = sorted(np.random.uniform(doa_range[0], doa_range[1], num_sources))
            while len(true_doas) > 1 and min([abs(true_doas[i+1] - true_doas[i]) for i in range(len(true_doas)-1)]) < min_separation:
                true_doas = sorted(np.random.uniform(doa_range[0], doa_range[1], num_sources))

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


def generate_comparison_report(config, output_path=None):
    """生成完整的对比分析报告"""
    print("\n=== Generating Comparison Report ===")

    if output_path is None:
        output_path = os.path.join(config['experiment']['output_dir'], 'reports/comparison_report.pdf')

    # 创建输出目录
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with PdfPages(output_path) as pdf:
        # 1. SNR性能对比
        print("Generating SNR comparison...")
        snr_range, snr_results = compare_snr_performance(config)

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
        snapshot_range, snapshot_results = compare_snapshot_performance(config)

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
        dataset_cfg = config['dataset']
        comparison_cfg = config['comparison']
        perf_test_cfg = comparison_cfg.get('performance_test', {})

        num_antennas = dataset_cfg['num_antennas']
        num_sources = dataset_cfg['num_sources']
        num_snapshots = dataset_cfg['snapshots']

        generator = DOADataGenerator(num_antennas=num_antennas, num_sources=num_sources, num_snapshots=num_snapshots)

        # 生成示例DOA
        doa_range = dataset_cfg['doa_range']
        true_doas = sorted(np.random.uniform(doa_range[0], doa_range[1], num_sources))
        while len(true_doas) > 1 and min([abs(true_doas[i+1] - true_doas[i]) for i in range(len(true_doas)-1)]) < dataset_cfg['min_separation']:
            true_doas = sorted(np.random.uniform(doa_range[0], doa_range[1], num_sources))

        snr_db = perf_test_cfg.get('fixed_snr_for_snapshot_test', 10)
        received_signal, _ = generator.generate_sample(true_doas, snr_db=snr_db)

        # 从配置创建算法实例（仅用于谱可视化的算法）
        methods = {}
        for algo in comparison_cfg['traditional']:
            if algo['enabled'] and algo['name'] in ['MUSIC', 'Bartlett', 'Capon']:
                name = algo['name']
                if name == 'MUSIC':
                    methods[name] = MUSIC(num_antennas=num_antennas, num_sources=num_sources)
                elif name == 'Bartlett':
                    methods[name] = Bartlett(num_antennas=num_antennas)
                elif name == 'Capon':
                    methods[name] = Capon(num_antennas=num_antennas)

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
        plt.title(f'Spectrum Comparison (SNR={snr_db}dB, True DOAs={[f"{doa:.1f}" for doa in true_doas]})', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)
        plt.tight_layout()
        pdf.savefig()
        plt.close()

    print(f"\n✓ Comparison report saved to {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description='Compare DOA estimation methods')
    parser.add_argument('--config', type=str, default='configs/experiments/exp1_baseline.yaml',
                       help='Path to configuration file')
    parser.add_argument('--output', type=str, default=None,
                       help='Output PDF path (overrides config)')
    parser.add_argument('--metrics_file', type=str, default=None,
                       help='Evaluation metrics file (optional)')

    args = parser.parse_args()

    # 加载配置文件
    print(f"Loading configuration from {args.config}")
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 生成对比报告
    output_path = generate_comparison_report(config, args.output)

    # 设置默认metrics_file路径
    if args.metrics_file is None:
        args.metrics_file = os.path.join(config['experiment']['output_dir'], 'metrics/evaluation_results.pkl')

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
