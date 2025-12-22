"""
可视化工具
用于绘制谱图、对比分析等
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")


def plot_spectrum(angles, spectrum, true_doas=None, estimated_doas=None,
                 title="Spatial Spectrum", save_path=None):
    """
    绘制空间谱

    Args:
        angles: 角度数组
        spectrum: 谱值数组
        true_doas: 真实DOA（可选）
        estimated_doas: 估计DOA（可选）
        title: 图标题
        save_path: 保存路径
    """
    plt.figure(figsize=(10, 6))
    plt.plot(angles, spectrum, 'b-', linewidth=2, label='Spectrum')

    if true_doas is not None:
        for doa in true_doas:
            plt.axvline(x=doa, color='g', linestyle='--', linewidth=2, label='True DOA')

    if estimated_doas is not None:
        for doa in estimated_doas:
            plt.axvline(x=doa, color='r', linestyle=':', linewidth=2, label='Estimated DOA')

    plt.xlabel('Angle (degrees)', fontsize=12)
    plt.ylabel('Spectrum (dB)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.tight_layout()
    plt.show()


def plot_multiple_spectrums(angles, spectrums_dict, true_doas=None,
                           title="Spectrum Comparison", save_path=None):
    """
    绘制多个算法的谱对比

    Args:
        angles: 角度数组
        spectrums_dict: 谱字典 {算法名: 谱数组}
        true_doas: 真实DOA（可选）
        title: 图标题
        save_path: 保存路径
    """
    plt.figure(figsize=(12, 7))

    colors = ['b', 'r', 'g', 'm', 'c', 'y']
    linestyles = ['-', '--', '-.', ':', '-', '--']

    for i, (method, spectrum) in enumerate(spectrums_dict.items()):
        plt.plot(angles, spectrum, color=colors[i % len(colors)],
                linestyle=linestyles[i % len(linestyles)],
                linewidth=2, label=method)

    if true_doas is not None:
        for doa in true_doas:
            plt.axvline(x=doa, color='k', linestyle='--', linewidth=1.5,
                       alpha=0.7, label='True DOA')

    plt.xlabel('Angle (degrees)', fontsize=12)
    plt.ylabel('Normalized Spectrum (dB)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.tight_layout()
    plt.show()


def plot_error_vs_snr(snr_range, errors_dict, metric_name="RMSE",
                     title=None, save_path=None):
    """
    绘制误差vs SNR曲线

    Args:
        snr_range: SNR范围
        errors_dict: 误差字典 {算法名: 误差数组}
        metric_name: 指标名称
        title: 图标题
        save_path: 保存路径
    """
    if title is None:
        title = f"{metric_name} vs SNR"

    plt.figure(figsize=(10, 6))

    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p']

    for i, (method, errors) in enumerate(errors_dict.items()):
        plt.plot(snr_range, errors, marker=markers[i % len(markers)],
                linewidth=2, markersize=8, label=method)

    plt.xlabel('SNR (dB)', fontsize=12)
    plt.ylabel(f'{metric_name} (degrees)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.tight_layout()
    plt.show()


def plot_error_vs_snapshots(snapshot_range, errors_dict, metric_name="RMSE",
                           title=None, save_path=None):
    """
    绘制误差vs快拍数曲线

    Args:
        snapshot_range: 快拍数范围
        errors_dict: 误差字典 {算法名: 误差数组}
        metric_name: 指标名称
        title: 图标题
        save_path: 保存路径
    """
    if title is None:
        title = f"{metric_name} vs Number of Snapshots"

    plt.figure(figsize=(10, 6))

    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p']

    for i, (method, errors) in enumerate(errors_dict.items()):
        plt.plot(snapshot_range, errors, marker=markers[i % len(markers)],
                linewidth=2, markersize=8, label=method)

    plt.xlabel('Number of Snapshots', fontsize=12)
    plt.ylabel(f'{metric_name} (degrees)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.tight_layout()
    plt.show()


def plot_metrics_comparison(metrics_dict, title="Performance Comparison",
                           save_path=None):
    """
    绘制多个算法的指标对比柱状图

    Args:
        metrics_dict: 指标字典 {算法名: {指标名: 值}}
        title: 图标题
        save_path: 保存路径
    """
    methods = list(metrics_dict.keys())
    metric_names = list(list(metrics_dict.values())[0].keys())

    x = np.arange(len(metric_names))
    width = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(14, 7))

    for i, method in enumerate(methods):
        values = [metrics_dict[method][metric] for metric in metric_names]
        offset = width * (i - len(methods) / 2 + 0.5)
        ax.bar(x + offset, values, width, label=method)

    ax.set_xlabel('Metrics', fontsize=12)
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, rotation=45, ha='right')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.tight_layout()
    plt.show()


def plot_confusion_heatmap(confusion_matrix, labels, title="Confusion Matrix",
                          save_path=None):
    """
    绘制混淆矩阵热图

    Args:
        confusion_matrix: 混淆矩阵
        labels: 标签列表
        title: 图标题
        save_path: 保存路径
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(confusion_matrix, annot=True, fmt='.2f', cmap='Blues',
               xticklabels=labels, yticklabels=labels, cbar_kws={'label': 'Count'})
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.title(title, fontsize=14)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.tight_layout()
    plt.show()


def plot_training_history(history, save_path=None):
    """
    绘制训练历史

    Args:
        history: 训练历史字典 {'train_loss': [], 'val_loss': [], ...}
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Loss
    if 'train_loss' in history:
        axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    if 'val_loss' in history:
        axes[0].plot(history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Metrics
    metric_keys = [k for k in history.keys() if 'loss' not in k.lower()]
    for key in metric_keys:
        axes[1].plot(history[key], label=key, linewidth=2)

    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Metric Value', fontsize=12)
    axes[1].set_title('Training Metrics', fontsize=14)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.tight_layout()
    plt.show()


def plot_2d_doa_scatter(true_doas, estimated_doas, title="DOA Estimation Results",
                       save_path=None):
    """
    绘制DOA估计散点图

    Args:
        true_doas: 真实DOA数组 (N, num_sources)
        estimated_doas: 估计DOA数组 (N, num_sources)
        title: 图标题
        save_path: 保存路径
    """
    plt.figure(figsize=(10, 10))

    # 展平数组
    true_flat = true_doas.flatten()
    est_flat = estimated_doas.flatten()

    plt.scatter(true_flat, est_flat, alpha=0.5, s=50)

    # 绘制理想线
    min_val = min(true_flat.min(), est_flat.min())
    max_val = max(true_flat.max(), est_flat.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Estimation')

    plt.xlabel('True DOA (degrees)', fontsize=12)
    plt.ylabel('Estimated DOA (degrees)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # 测试可视化函数
    print("Testing visualization functions...")

    # 测试谱图
    angles = np.linspace(-90, 90, 361)
    spectrum = -10 * np.log10(1 + ((angles + 30) / 10) ** 2) - 10 * np.log10(1 + ((angles - 20) / 10) ** 2)
    plot_spectrum(angles, spectrum, true_doas=[-30, 20], estimated_doas=[-29, 21],
                 title="Test Spectrum")
