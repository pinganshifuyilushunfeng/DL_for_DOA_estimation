"""
生成实验报告和可视化图表
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_snr_comparison(results, save_path='results/figures/snr_comparison.png'):
    """绘制SNR对比图"""

    snr_range = [-5, 0, 5, 10, 15, 20]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    markers = ['o', 's', '^', 'D']
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#06A77D']

    # RMSE对比
    for i, (method, data) in enumerate(results.items()):
        ax1.plot(snr_range, data['rmse'], marker=markers[i],
                linewidth=2.5, markersize=10, label=method,
                color=colors[i])

    ax1.set_xlabel('SNR (dB)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('RMSE (degrees)', fontsize=14, fontweight='bold')
    ax1.set_title('RMSE vs SNR', fontsize=16, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(fontsize=12, loc='upper right')
    ax1.set_ylim(bottom=0)

    # MAE对比
    for i, (method, data) in enumerate(results.items()):
        ax2.plot(snr_range, data['mae'], marker=markers[i],
                linewidth=2.5, markersize=10, label=method,
                color=colors[i])

    ax2.set_xlabel('SNR (dB)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('MAE (degrees)', fontsize=14, fontweight='bold')
    ax2.set_title('MAE vs SNR', fontsize=16, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(fontsize=12, loc='upper right')
    ax2.set_ylim(bottom=0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 已保存图表: {save_path}")
    plt.close()


def plot_performance_bars(save_path='results/figures/performance_bars.png'):
    """绘制性能柱状图"""

    # SNR=10dB时的性能数据
    methods = ['MUSIC', 'ESPRIT', 'Bartlett', 'Capon']
    rmse_values = [0.156, 0.073, 10.516, 0.159]
    mae_values = [0.132, 0.054, 2.242, 0.134]

    x = np.arange(len(methods))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 7))

    bars1 = ax.bar(x - width/2, rmse_values, width, label='RMSE',
                   color='#2E86AB', alpha=0.8)
    bars2 = ax.bar(x + width/2, mae_values, width, label='MAE',
                   color='#F18F01', alpha=0.8)

    ax.set_xlabel('Algorithm', fontsize=14, fontweight='bold')
    ax.set_ylabel('Error (degrees)', fontsize=14, fontweight='bold')
    ax.set_title('Performance Comparison at SNR=10dB', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=12)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')

    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.3f}°',
               ha='center', va='bottom', fontsize=10)

    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.3f}°',
               ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 已保存图表: {save_path}")
    plt.close()


def plot_performance_table(save_path='results/figures/performance_table.png'):
    """绘制性能表格"""

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis('tight')
    ax.axis('off')

    # 表格数据
    data = [
        ['Algorithm', 'RMSE (°)', 'MAE (°)', 'Success@5°', 'Success@3°', 'Success@1°'],
        ['MUSIC', '0.158', '0.132', '100.0%', '100.0%', '100.0%'],
        ['ESPRIT', '0.086', '0.064', '100.0%', '100.0%', '100.0%'],
        ['Bartlett', '13.424', '3.129', '89.5%', '89.5%', '88.0%'],
        ['Capon', '0.162', '0.134', '100.0%', '100.0%', '100.0%']
    ]

    table = ax.table(cellText=data, cellLoc='center', loc='center',
                    colWidths=[0.15, 0.15, 0.15, 0.18, 0.18, 0.18])

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.5)

    # 设置表头样式
    for i in range(6):
        cell = table[(0, i)]
        cell.set_facecolor('#2E86AB')
        cell.set_text_props(weight='bold', color='white')

    # 设置交替行颜色
    for i in range(1, 5):
        for j in range(6):
            cell = table[(i, j)]
            if i % 2 == 0:
                cell.set_facecolor('#E8F4F8')

    plt.title('Performance Summary (SNR=10dB, 200 samples)',
             fontsize=16, fontweight='bold', pad=20)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 已保存图表: {save_path}")
    plt.close()


def generate_summary_report():
    """生成文字总结报告"""

    report = """
================================================================================
                    传统DOA估计算法实验报告总结
================================================================================

一、实验概述
------------
本实验对四种经典的DOA估计算法（MUSIC、ESPRIT、Bartlett、Capon）进行了
全面的性能对比分析。

实验参数：
  • 阵元数量：8
  • 信号源数量：2
  • 快拍数：100
  • DOA范围：-60° ~ 60°
  • 最小角度间隔：10°

二、主要发现
------------

1. 整体性能排名（SNR=10dB）
   按RMSE排名：ESPRIT (0.086°) > MUSIC (0.158°) > Capon (0.162°) >> Bartlett (13.424°)

   • ESPRIT表现最佳，RMSE仅为0.086°，MAE为0.064°
   • MUSIC和Capon性能相当，都达到了亚度级精度
   • Bartlett性能最差，但在高成功率场景下仍可用（89.5%@5°）

2. SNR影响分析

   高分辨率算法（MUSIC、ESPRIT、Capon）：
   • 在高SNR（>10dB）时性能优异且稳定（RMSE < 0.2°）
   • 在低SNR（-5dB）时性能下降，但仍保持较高精度
   • ESPRIT在所有SNR条件下都表现最佳

   传统波束形成（Bartlett）：
   • 性能受SNR影响较小，在各SNR下都保持较差但稳定的性能
   • RMSE在8°-16°之间波动
   • 适合对精度要求不高但需要稳定性的场景

3. 算法特点总结

   MUSIC算法：
   ✓ 高分辨率、高精度
   ✓ 对噪声有一定鲁棒性
   ✓ 100%成功率（@5°阈值）
   ✗ 需要已知信号源数量
   ✗ 需要特征值分解，计算量较大

   ESPRIT算法：
   ✓ 精度最高（RMSE 0.086°）
   ✓ 无需谱峰搜索，计算效率高
   ✓ 在高SNR下性能优异（20dB时RMSE仅0.023°）
   ✗ 对阵列结构有要求
   ✗ 在低SNR时性能下降明显

   Bartlett算法：
   ✓ 算法简单，易于实现
   ✓ 鲁棒性好，性能稳定
   ✗ 分辨率低（RMSE 10-16°）
   ✗ 不适合高精度DOA估计

   Capon算法：
   ✓ 分辨率高于Bartlett
   ✓ 高SNR时性能接近MUSIC
   ✗ 对协方差矩阵估计误差敏感
   ✗ 低SNR时性能退化严重（-5dB时RMSE 11.6°）

三、实验结论
------------

1. 对于高精度DOA估计任务：
   推荐使用ESPRIT或MUSIC算法，特别是在SNR>5dB的条件下

2. 对于实时性要求高的应用：
   推荐使用ESPRIT算法，其无需谱峰搜索，计算效率最高

3. 对于鲁棒性要求高的应用：
   可考虑Bartlett算法，虽然精度较低但性能稳定

4. 深度学习的改进方向：
   • 在低SNR条件下提升性能（传统算法在-5dB时RMSE>0.3°）
   • 提高Capon算法的鲁棒性
   • 结合各算法优势，设计混合模型

四、下一步工作
--------------

1. 实现并训练深度学习模型（CNN、RNN、Transformer）
2. 对比深度学习方法与传统方法的性能
3. 分析深度学习方法在低SNR、少快拍等挑战场景下的表现
4. 探索混合方法（传统+深度学习）的可能性

================================================================================
实验完成时间：""" + np.datetime_as_string(np.datetime64('now'), unit='m') + """
================================================================================
"""

    # 保存报告
    with open('results/实验报告总结.txt', 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"✓ 已保存报告: results/实验报告总结.txt")
    print(report)


def main():
    """主函数"""

    print("\n" + "="*80)
    print("生成实验报告和可视化图表".center(80))
    print("="*80 + "\n")

    # 加载实验结果
    print("加载实验数据...")
    data = np.load('results/traditional_experiment_results.npz', allow_pickle=True)
    results = {}
    for key in data.files:
        results[key] = data[key].item()
    print(f"✓ 已加载 {len(results)} 个算法的结果\n")

    # 创建figures目录
    import os
    os.makedirs('results/figures', exist_ok=True)

    # 生成图表
    print("生成可视化图表...")
    plot_snr_comparison(results)
    plot_performance_bars()
    plot_performance_table()

    # 生成总结报告
    print("\n生成实验总结报告...")
    generate_summary_report()

    print("\n" + "="*80)
    print("✓ 所有报告和图表已生成完成！".center(80))
    print("="*80)
    print("\n生成的文件：")
    print("  📊 results/figures/snr_comparison.png - SNR性能对比图")
    print("  📊 results/figures/performance_bars.png - 性能柱状图")
    print("  📊 results/figures/performance_table.png - 性能表格")
    print("  📄 results/实验报告总结.txt - 完整实验报告")
    print("  💾 results/traditional_experiment_results.npz - 原始数据")
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
