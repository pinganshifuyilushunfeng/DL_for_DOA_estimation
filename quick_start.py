"""
快速开始示例
演示如何使用本框架进行DOA估计
"""

import numpy as np
import matplotlib.pyplot as plt
from src.traditional import MUSIC, ESPRIT, Bartlett, Capon
from src.utils.data_generator import DOADataGenerator
from src.utils.visualization import plot_multiple_spectrums


def demo_traditional_methods():
    """演示传统方法"""
    print("="*70)
    print("传统DOA估计算法演示".center(70))
    print("="*70)

    # 参数设置
    num_antennas = 8
    num_sources = 2
    num_snapshots = 100
    true_doas = [-30, 20]  # 真实DOA
    snr_db = 10

    print(f"\n实验参数：")
    print(f"  天线阵元数：{num_antennas}")
    print(f"  信号源数量：{num_sources}")
    print(f"  快拍数：{num_snapshots}")
    print(f"  真实DOA：{true_doas}°")
    print(f"  信噪比：{snr_db} dB")

    # 生成测试数据
    print("\n生成测试数据...")
    generator = DOADataGenerator(num_antennas=num_antennas,
                                num_sources=num_sources,
                                num_snapshots=num_snapshots)
    received_signal, _ = generator.generate_sample(true_doas, snr_db)

    # 创建算法实例
    music = MUSIC(num_antennas=num_antennas, num_sources=num_sources)
    esprit = ESPRIT(num_antennas=num_antennas, num_sources=num_sources)
    bartlett = Bartlett(num_antennas=num_antennas)
    capon = Capon(num_antennas=num_antennas)

    # 运行算法
    angles = np.linspace(-90, 90, 361)

    print("\n运行算法...")
    print("-" * 70)

    # MUSIC
    spectrum_music, _, doa_music = music.estimate_doa(received_signal, angles)
    print(f"MUSIC    估计DOA: {[f'{d:.2f}' for d in doa_music]}°")
    print(f"         估计误差: {[f'{abs(e-t):.2f}' for e, t in zip(sorted(doa_music), sorted(true_doas))]}°")

    # ESPRIT
    doa_esprit = esprit.estimate_doa(received_signal)
    print(f"ESPRIT   估计DOA: {[f'{d:.2f}' for d in doa_esprit]}°")
    print(f"         估计误差: {[f'{abs(e-t):.2f}' for e, t in zip(sorted(doa_esprit), sorted(true_doas))]}°")

    # Bartlett
    spectrum_bartlett, _, doa_bartlett = bartlett.estimate_doa(received_signal, angles)
    print(f"Bartlett 估计DOA: {[f'{d:.2f}' for d in doa_bartlett]}°")
    print(f"         估计误差: {[f'{abs(e-t):.2f}' for e, t in zip(sorted(doa_bartlett), sorted(true_doas))]}°")

    # Capon
    spectrum_capon, _, doa_capon = capon.estimate_doa(received_signal, angles)
    print(f"Capon    估计DOA: {[f'{d:.2f}' for d in doa_capon]}°")
    print(f"         估计误差: {[f'{abs(e-t):.2f}' for e, t in zip(sorted(doa_capon), sorted(true_doas))]}°")

    print("-" * 70)

    # 绘制谱对比图
    print("\n生成对比图...")
    spectrums_dict = {
        'MUSIC': spectrum_music,
        'Bartlett': spectrum_bartlett,
        'Capon': spectrum_capon
    }

    plot_multiple_spectrums(angles, spectrums_dict, true_doas=true_doas,
                           title=f"DOA估计谱对比 (SNR={snr_db}dB, 真实DOA={true_doas}°)")


def demo_snr_comparison():
    """演示不同SNR下的性能对比"""
    print("\n" + "="*70)
    print("不同SNR下的性能对比".center(70))
    print("="*70)

    # 参数设置
    num_antennas = 8
    num_sources = 2
    num_snapshots = 100
    true_doas = [-30, 20]
    snr_range = [-5, 0, 5, 10, 15, 20]

    methods = {
        'MUSIC': MUSIC(num_antennas=num_antennas, num_sources=num_sources),
        'ESPRIT': ESPRIT(num_antennas=num_antennas, num_sources=num_sources),
        'Capon': Capon(num_antennas=num_antennas)
    }

    results = {method: [] for method in methods.keys()}

    print(f"\n测试参数：")
    print(f"  SNR范围：{snr_range} dB")
    print(f"  每个SNR测试样本数：50")

    for snr in snr_range:
        print(f"\n测试 SNR = {snr} dB...")
        errors = {method: [] for method in methods.keys()}

        # 生成50个样本测试
        for _ in range(50):
            generator = DOADataGenerator(num_antennas=num_antennas,
                                       num_sources=num_sources,
                                       num_snapshots=num_snapshots)
            received_signal, _ = generator.generate_sample(true_doas, snr)

            for method_name, algorithm in methods.items():
                try:
                    if method_name == 'ESPRIT':
                        doas = algorithm.estimate_doa(received_signal)
                    else:
                        _, _, doas = algorithm.estimate_doa(received_signal)

                    if len(doas) == len(true_doas):
                        error = np.mean(np.abs(np.sort(doas) - np.sort(true_doas)))
                        errors[method_name].append(error)
                except:
                    pass

        # 计算平均RMSE
        for method_name in methods.keys():
            if errors[method_name]:
                rmse = np.sqrt(np.mean(np.array(errors[method_name])**2))
                results[method_name].append(rmse)
                print(f"  {method_name:8s} RMSE: {rmse:.3f}°")
            else:
                results[method_name].append(np.nan)

    # 绘制结果
    plt.figure(figsize=(10, 6))
    markers = ['o', 's', '^']

    for i, (method, rmse_list) in enumerate(results.items()):
        plt.plot(snr_range, rmse_list, marker=markers[i], linewidth=2,
                markersize=8, label=method)

    plt.xlabel('SNR (dB)', fontsize=12)
    plt.ylabel('RMSE (degrees)', fontsize=12)
    plt.title('RMSE vs SNR 对比', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.show()


def main():
    """主函数"""
    print("\n" + "="*70)
    print("基于深度学习的谱估计算法 - 快速开始示例".center(70))
    print("="*70)

    # 演示1：传统方法基本使用
    demo_traditional_methods()

    # 演示2：SNR性能对比
    user_input = input("\n是否继续运行SNR性能对比演示？(y/n): ")
    if user_input.lower() == 'y':
        demo_snr_comparison()

    print("\n" + "="*70)
    print("演示完成！".center(70))
    print("="*70)
    print("\n下一步操作：")
    print("1. 生成训练数据：python -c \"from src.utils.data_generator import generate_training_data; generate_training_data()\"")
    print("2. 训练深度学习模型：python train.py --model cnn --epochs 100")
    print("3. 评估模型：python evaluate.py --model all")
    print("4. 生成对比报告：python compare.py")
    print("\n详细文档请查看 README.md 和 实验报告.md")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
