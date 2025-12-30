"""
DOA估计算法对比评估模块
Comparison and Evaluation Module for DOA Estimation
"""

import numpy as np
import torch
import pickle
import json
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端

# 配置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

from src.traditional import MUSIC, ESPRIT, Bartlett, Capon


class DOAComparator:
    """DOA算法对比器"""

    def __init__(self, config):
        """
        初始化对比器

        Args:
            config: 实验配置
        """
        self.config = config
        self.output_dir = Path(config['experiment']['output_dir'])
        self.figures_dir = self.output_dir / 'figures'
        self.reports_dir = self.output_dir / 'reports'

        # 创建目录
        self.figures_dir.mkdir(exist_ok=True, parents=True)
        self.reports_dir.mkdir(exist_ok=True, parents=True)

        # 数据集配置
        self.num_antennas = config['dataset']['num_antennas']
        self.num_sources = config['dataset']['num_sources']

        # 设置设备
        self.device = self._setup_device(config['system']['device'])

        # 结果存储
        self.results = {}
        self.test_data = None  # 保存测试数据供绘图使用

    def _setup_device(self, device_config):
        """设置计算设备"""
        if device_config == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            return torch.device(device_config)

    def load_test_data(self):
        """加载测试数据"""
        data_dir = Path(self.config['dataset']['save_dir'])
        test_data_path = data_dir / 'test_data.pkl'

        print(f"   加载测试数据: {test_data_path}")
        with open(test_data_path, 'rb') as f:
            test_data = pickle.load(f)

        print(f"   测试样本数: {len(test_data['covariance_matrices'])}")
        return test_data

    def load_trained_model(self, model):
        """加载训练好的模型"""
        model_path = self.output_dir / 'models' / 'best_model.pth'

        print(f"   加载模型: {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()

        return model

    def evaluate_deep_learning(self, model, test_data):
        """评估深度学习模型"""
        print("   评估深度学习模型...")

        covariance_matrices = test_data['covariance_matrices']
        true_doas = test_data['doas']
        snrs = test_data['snrs']

        predictions = []
        spectrums = []  # 保存谱估计结果

        with torch.no_grad():
            for cov_matrix in tqdm(covariance_matrices, desc="   DL预测"):
                # 准备输入 - 协方差矩阵是复数，需要分成实部和虚部两个通道
                real_part = np.real(cov_matrix)
                imag_part = np.imag(cov_matrix)
                # 堆叠成 (2, H, W) 形状
                cov_2channel = np.stack([real_part, imag_part], axis=0)
                cov_tensor = torch.from_numpy(cov_2channel).float().unsqueeze(0).to(self.device)

                # 模型预测（输出是logits）
                logits = model(cov_tensor)
                logits_np = logits.cpu().numpy()[0]

                # 转换为概率（用于可视化）
                probs = torch.sigmoid(logits).cpu().numpy()[0]
                spectrums.append(probs)  # 保存概率谱用于可视化

                # 从logits提取DOA
                doa_pred = self._extract_doa_from_logits(logits_np)
                predictions.append(doa_pred)

        # 存储结果
        self.results['CNN_DOA'] = {
            'predictions': predictions,
            'true_doas': true_doas,
            'snrs': snrs,
            'spectrums': spectrums  # 保存谱数据
        }

        return predictions

    def evaluate_traditional_methods(self, test_data):
        """评估传统算法"""
        print("   评估传统算法...")

        received_signals = test_data['received_signals']
        true_doas = test_data['doas']
        snrs = test_data['snrs']

        traditional_algos = self.config['comparison']['traditional']

        for algo_config in traditional_algos:
            if not algo_config['enabled']:
                continue

            algo_name = algo_config['name']
            print(f"     评估 {algo_name}...")

            predictions = self._run_traditional_algorithm(
                algo_name,
                algo_config.get('params', {}),
                received_signals
            )

            # 存储结果
            self.results[algo_name] = {
                'predictions': predictions,
                'true_doas': true_doas,
                'snrs': snrs
            }

    def _run_traditional_algorithm(self, algo_name, params, received_signals):
        """运行传统算法"""
        predictions = []

        # 创建算法实例
        if algo_name == 'MUSIC':
            algo = MUSIC(
                num_antennas=self.num_antennas,
                num_sources=self.num_sources
            )
        elif algo_name == 'ESPRIT':
            algo = ESPRIT(
                num_antennas=self.num_antennas,
                num_sources=self.num_sources
            )
        elif algo_name == 'Capon':
            algo = Capon(num_antennas=self.num_antennas)
        elif algo_name == 'Bartlett':
            algo = Bartlett(num_antennas=self.num_antennas)
        else:
            raise ValueError(f"Unknown algorithm: {algo_name}")

        # 对每个测试样本进行估计
        for signal in tqdm(received_signals, desc=f"     {algo_name}"):
            try:
                if algo_name == 'ESPRIT':
                    doa_est = algo.estimate_doa(signal)
                else:
                    _, _, doa_est = algo.estimate_doa(signal)

                # 确保返回固定数量的DOA
                if len(doa_est) < self.num_sources:
                    doa_est = doa_est + [0.0] * (self.num_sources - len(doa_est))
                elif len(doa_est) > self.num_sources:
                    doa_est = doa_est[:self.num_sources]

                predictions.append(sorted(doa_est))
            except Exception as e:
                # 如果算法失败，使用默认值
                predictions.append([0.0] * self.num_sources)

        return predictions

    def _extract_doa_from_logits(self, logits):
        """从logits中提取DOA角度（用于二分类输出）"""
        # 转换为概率
        probs = 1 / (1 + np.exp(-logits))  # sigmoid

        # 角度网格
        angles = np.linspace(-90, 90, len(logits))

        # 找到概率峰值
        peaks = []
        for i in range(1, len(probs) - 1):
            if probs[i] > probs[i-1] and probs[i] > probs[i+1]:
                peaks.append((probs[i], angles[i]))

        # 按概率排序，取前num_sources个
        peaks.sort(reverse=True)
        doa_estimates = [angle for _, angle in peaks[:self.num_sources]]

        # 确保返回固定数量的DOA
        if len(doa_estimates) < self.num_sources:
            doa_estimates = doa_estimates + [0.0] * (self.num_sources - len(doa_estimates))

        return sorted(doa_estimates[:self.num_sources])

    def _extract_doa_from_spectrum(self, spectrum):
        """从谱密度中提取DOA角度（保留用于传统算法）"""
        # 角度网格
        angles = np.linspace(-90, 90, len(spectrum))

        # 找到谱峰
        peaks = []
        for i in range(1, len(spectrum) - 1):
            if spectrum[i] > spectrum[i-1] and spectrum[i] > spectrum[i+1]:
                peaks.append((spectrum[i], angles[i]))

        # 按谱值排序，取前num_sources个
        peaks.sort(reverse=True)
        doa_estimates = [angle for _, angle in peaks[:self.num_sources]]

        # 确保返回固定数量的DOA
        if len(doa_estimates) < self.num_sources:
            doa_estimates = doa_estimates + [0.0] * (self.num_sources - len(doa_estimates))

        return sorted(doa_estimates)

    def compute_metrics(self):
        """计算评估指标"""
        print("   计算评估指标...")

        metrics = {}

        for method_name, result in self.results.items():
            predictions = np.array(result['predictions'])
            true_doas = np.array(result['true_doas'])

            # RMSE (Root Mean Square Error)
            rmse = self._compute_rmse(predictions, true_doas)

            # MAE (Mean Absolute Error)
            mae = self._compute_mae(predictions, true_doas)

            # Success Rate (不同阈值)
            sr_5deg = self._compute_success_rate(predictions, true_doas, threshold=5.0)
            sr_3deg = self._compute_success_rate(predictions, true_doas, threshold=3.0)
            sr_1deg = self._compute_success_rate(predictions, true_doas, threshold=1.0)

            metrics[method_name] = {
                'RMSE': rmse,
                'MAE': mae,
                'Success_Rate_5deg': sr_5deg,
                'Success_Rate_3deg': sr_3deg,
                'Success_Rate_1deg': sr_1deg
            }

        self.metrics = metrics
        return metrics

    def _compute_rmse(self, predictions, true_doas):
        """计算RMSE"""
        errors = predictions - true_doas
        rmse = np.sqrt(np.mean(errors ** 2))
        return rmse

    def _compute_mae(self, predictions, true_doas):
        """计算MAE"""
        errors = np.abs(predictions - true_doas)
        mae = np.mean(errors)
        return mae

    def _compute_success_rate(self, predictions, true_doas, threshold):
        """计算成功率"""
        errors = np.abs(predictions - true_doas)
        # 对于每个样本，如果所有DOA的误差都小于阈值，则认为成功
        success = np.all(errors <= threshold, axis=1)
        success_rate = np.mean(success) * 100
        return success_rate

    def compute_metrics_vs_snr(self):
        """计算不同SNR下的指标"""
        print("   计算SNR相关指标...")

        # 获取SNR范围
        snr_range = self.config['dataset']['snr']['test']['range']
        num_strata = self.config['dataset']['snr']['test']['num_strata']

        # 创建SNR区间
        snr_bins = np.linspace(snr_range[0], snr_range[1], num_strata + 1)
        snr_centers = (snr_bins[:-1] + snr_bins[1:]) / 2

        metrics_vs_snr = {}

        for method_name, result in self.results.items():
            predictions = np.array(result['predictions'])
            true_doas = np.array(result['true_doas'])
            snrs = np.array(result['snrs'])

            rmse_vs_snr = []
            mae_vs_snr = []

            for i in range(len(snr_bins) - 1):
                # 找到当前SNR区间的样本
                mask = (snrs >= snr_bins[i]) & (snrs < snr_bins[i+1])

                if np.sum(mask) > 0:
                    pred_subset = predictions[mask]
                    true_subset = true_doas[mask]

                    rmse = self._compute_rmse(pred_subset, true_subset)
                    mae = self._compute_mae(pred_subset, true_subset)

                    rmse_vs_snr.append(rmse)
                    mae_vs_snr.append(mae)
                else:
                    rmse_vs_snr.append(np.nan)
                    mae_vs_snr.append(np.nan)

            metrics_vs_snr[method_name] = {
                'snr_centers': snr_centers,
                'rmse': rmse_vs_snr,
                'mae': mae_vs_snr
            }

        self.metrics_vs_snr = metrics_vs_snr
        return metrics_vs_snr

    def generate_visualizations(self):
        """生成可视化图表"""
        print("   生成可视化图表...")

        # 1. 指标对比柱状图
        self._plot_metrics_comparison()

        # 2. SNR vs 性能曲线
        self._plot_metrics_vs_snr()

        # 3. 示例预测结果
        self._plot_example_predictions()

        # 4. 误差分布直方图
        self._plot_error_distribution()

        # 5. 传统算法谱估计对比
        self._plot_spectrum_comparison()

    def _plot_metrics_comparison(self):
        """绘制指标对比柱状图"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Algorithm Performance Comparison', fontsize=16, fontweight='bold')

        methods = list(self.metrics.keys())

        # RMSE
        rmse_values = [self.metrics[m]['RMSE'] for m in methods]
        axes[0, 0].bar(methods, rmse_values, color='steelblue', alpha=0.8)
        axes[0, 0].set_ylabel('RMSE (degrees)', fontsize=12)
        axes[0, 0].set_title('Root Mean Square Error', fontsize=12, fontweight='bold')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(axis='y', alpha=0.3)

        # MAE
        mae_values = [self.metrics[m]['MAE'] for m in methods]
        axes[0, 1].bar(methods, mae_values, color='coral', alpha=0.8)
        axes[0, 1].set_ylabel('MAE (degrees)', fontsize=12)
        axes[0, 1].set_title('Mean Absolute Error', fontsize=12, fontweight='bold')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(axis='y', alpha=0.3)

        # Success Rate (5deg)
        sr5_values = [self.metrics[m]['Success_Rate_5deg'] for m in methods]
        axes[1, 0].bar(methods, sr5_values, color='seagreen', alpha=0.8)
        axes[1, 0].set_ylabel('Success Rate (%)', fontsize=12)
        axes[1, 0].set_title('Success Rate (threshold=5 deg)', fontsize=12, fontweight='bold')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].set_ylim([0, 100])
        axes[1, 0].grid(axis='y', alpha=0.3)

        # Success Rate (1deg)
        sr1_values = [self.metrics[m]['Success_Rate_1deg'] for m in methods]
        axes[1, 1].bar(methods, sr1_values, color='mediumpurple', alpha=0.8)
        axes[1, 1].set_ylabel('Success Rate (%)', fontsize=12)
        axes[1, 1].set_title('Success Rate (threshold=1 deg)', fontsize=12, fontweight='bold')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].set_ylim([0, 100])
        axes[1, 1].grid(axis='y', alpha=0.3)

        plt.tight_layout()
        save_path = self.figures_dir / 'metrics_comparison.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"     保存: {save_path}")

    def _plot_metrics_vs_snr(self):
        """绘制SNR vs 性能曲线"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle('Performance vs SNR', fontsize=16, fontweight='bold')

        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

        for idx, (method_name, data) in enumerate(self.metrics_vs_snr.items()):
            snr_centers = data['snr_centers']
            rmse = data['rmse']
            mae = data['mae']

            color = colors[idx % len(colors)]

            # RMSE vs SNR
            axes[0].plot(snr_centers, rmse, 'o-', label=method_name,
                        color=color, linewidth=2, markersize=8, alpha=0.8)

            # MAE vs SNR
            axes[1].plot(snr_centers, mae, 'o-', label=method_name,
                        color=color, linewidth=2, markersize=8, alpha=0.8)

        axes[0].set_xlabel('SNR (dB)', fontsize=12)
        axes[0].set_ylabel('RMSE (degrees)', fontsize=12)
        axes[0].set_title('RMSE vs SNR', fontsize=12, fontweight='bold')
        axes[0].legend(loc='best', fontsize=10)
        axes[0].grid(True, alpha=0.3)

        axes[1].set_xlabel('SNR (dB)', fontsize=12)
        axes[1].set_ylabel('MAE (degrees)', fontsize=12)
        axes[1].set_title('MAE vs SNR', fontsize=12, fontweight='bold')
        axes[1].legend(loc='best', fontsize=10)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = self.figures_dir / 'metrics_vs_snr.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"     保存: {save_path}")

    def _plot_example_predictions(self):
        """绘制示例预测结果"""
        num_samples = min(6, len(self.results['CNN_DOA']['predictions']))

        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        fig.suptitle('Example Prediction Results', fontsize=16, fontweight='bold')

        axes = axes.flatten()

        methods = list(self.results.keys())
        colors = plt.cm.Set3(np.linspace(0, 1, len(methods)))

        for i in range(num_samples):
            ax = axes[i]

            # 真实值
            true_doas = self.results['CNN_DOA']['true_doas'][i]
            snr = self.results['CNN_DOA']['snrs'][i]

            # 绘制真实值
            for doa in true_doas:
                ax.axvline(doa, color='black', linestyle='--', linewidth=2,
                          label='True' if doa == true_doas[0] else '')

            # 绘制各方法的预测
            y_offset = 0
            for method_idx, method_name in enumerate(methods):
                pred_doas = self.results[method_name]['predictions'][i]

                for doa in pred_doas:
                    ax.plot(doa, y_offset, 'o', color=colors[method_idx],
                           markersize=10, alpha=0.7)

                ax.text(-85, y_offset, method_name, fontsize=9,
                       verticalalignment='center')
                y_offset += 1

            ax.set_xlim([-90, 90])
            ax.set_ylim([-0.5, len(methods) - 0.5])
            ax.set_xlabel('DOA (degrees)', fontsize=10)
            ax.set_title(f'Sample {i+1} (SNR={snr:.1f}dB)', fontsize=10)
            ax.set_yticks([])
            ax.grid(axis='x', alpha=0.3)

            if i == 0:
                ax.legend(loc='upper right', fontsize=8)

        plt.tight_layout()
        save_path = self.figures_dir / 'example_predictions.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"     保存: {save_path}")

    def _plot_error_distribution(self):
        """绘制误差分布直方图"""
        n_methods = len(self.results)
        fig, axes = plt.subplots(1, n_methods, figsize=(5 * n_methods, 4))

        if n_methods == 1:
            axes = [axes]

        fig.suptitle('DOA Estimation Error Distribution', fontsize=16, fontweight='bold')

        for idx, (method_name, result) in enumerate(self.results.items()):
            predictions = np.array(result['predictions'])
            true_doas = np.array(result['true_doas'])

            errors = predictions - true_doas
            errors_flat = errors.flatten()

            axes[idx].hist(errors_flat, bins=50, color='steelblue',
                          alpha=0.7, edgecolor='black')
            axes[idx].axvline(0, color='red', linestyle='--', linewidth=2)
            axes[idx].set_xlabel('Error (degrees)', fontsize=12)
            axes[idx].set_ylabel('Frequency', fontsize=12)
            axes[idx].set_title(f'{method_name}\n(Mean={np.mean(errors_flat):.2f}°, '
                               f'Std={np.std(errors_flat):.2f}°)',
                               fontsize=12, fontweight='bold')
            axes[idx].grid(axis='y', alpha=0.3)

        plt.tight_layout()
        save_path = self.figures_dir / 'error_distribution.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"     保存: {save_path}")

    def _plot_spectrum_comparison(self):
        """绘制所有算法的谱估计对比图"""
        # 选择几个典型样本展示谱估计结果
        num_samples = min(6, len(self.test_data['received_signals']))
        sample_indices = np.linspace(0, len(self.test_data['received_signals'])-1, num_samples, dtype=int)

        # 角度网格
        angles = np.linspace(-90, 90, 361)
        cnn_angles = np.linspace(-90, 90, 181)  # CNN的角度网格

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Spectrum Estimation Comparison (All Methods)',
                    fontsize=16, fontweight='bold')
        axes = axes.flatten()

        # 定义颜色和线型
        method_styles = {
            'CNN_DOA': {'color': '#e74c3c', 'linestyle': '-', 'linewidth': 2.0, 'label': 'CNN-DOA'},
            'MUSIC': {'color': '#1f77b4', 'linestyle': '-', 'linewidth': 1.8, 'label': 'MUSIC'},
            'Capon': {'color': '#ff7f0e', 'linestyle': '--', 'linewidth': 1.5, 'label': 'Capon (MVDR)'},
            'Bartlett': {'color': '#2ca02c', 'linestyle': '-.', 'linewidth': 1.5, 'label': 'Bartlett'}
        }

        # 为每个样本绘制谱对比
        for plot_idx, sample_idx in enumerate(sample_indices):
            ax = axes[plot_idx]

            signal = self.test_data['received_signals'][sample_idx]
            true_doa = self.test_data['doas'][sample_idx]
            snr = self.test_data['snrs'][sample_idx]

            # 绘制每个算法的谱
            for method_name in self.results.keys():
                if method_name == 'ESPRIT':
                    continue  # ESPRIT不产生谱

                if method_name == 'CNN_DOA':
                    # 使用保存的CNN谱
                    spectrum = self.results['CNN_DOA']['spectrums'][sample_idx]
                    # 归一化到dB
                    spectrum_db = 10 * np.log10(spectrum / np.max(spectrum) + 1e-10)
                    ax.plot(cnn_angles, spectrum_db,
                           color=method_styles[method_name]['color'],
                           linestyle=method_styles[method_name]['linestyle'],
                           linewidth=method_styles[method_name]['linewidth'],
                           label=method_styles[method_name]['label'],
                           alpha=0.9)
                else:
                    # 计算传统算法的谱
                    if method_name == 'MUSIC':
                        algo = MUSIC(num_antennas=self.num_antennas,
                                   num_sources=self.num_sources)
                        spectrum, _, _ = algo.estimate_doa(signal, angles)
                    elif method_name == 'Capon':
                        algo = Capon(num_antennas=self.num_antennas)
                        spectrum, _, _ = algo.estimate_doa(signal, angles)
                    elif method_name == 'Bartlett':
                        algo = Bartlett(num_antennas=self.num_antennas)
                        spectrum, _, _ = algo.estimate_doa(signal, angles)
                    else:
                        continue

                    ax.plot(angles, spectrum,
                           color=method_styles[method_name]['color'],
                           linestyle=method_styles[method_name]['linestyle'],
                           linewidth=method_styles[method_name]['linewidth'],
                           label=method_styles[method_name]['label'],
                           alpha=0.8)

            # 标记真实DOA位置
            for doa in true_doa:
                ax.axvline(doa, color='red', linestyle='--', linewidth=2, alpha=0.7,
                          label='True DOA' if doa == true_doa[0] else '')

            # 设置图表属性
            ax.set_xlabel('Angle (degrees)', fontsize=11)
            ax.set_ylabel('Normalized Spectrum (dB)', fontsize=11)
            ax.set_title(f'Sample {sample_idx+1} (SNR={snr:.1f} dB)\nTrue DOA: [{true_doa[0]:.1f}°, {true_doa[1]:.1f}°]',
                        fontsize=11, fontweight='bold')
            ax.legend(fontsize=8, loc='upper right', framealpha=0.9)
            ax.grid(True, alpha=0.3, linestyle=':', linewidth=0.5)
            ax.set_xlim([-90, 90])
            ax.set_ylim([-60, 5])  # 固定y轴范围以便比较

        plt.tight_layout()
        save_path = self.figures_dir / 'spectrum_comparison.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"     保存: {save_path}")

    def generate_report(self):
        """生成对比报告"""
        print("   生成对比报告...")

        # 1. JSON格式报告
        report_data = {
            'experiment': self.config['experiment']['name'],
            'description': self.config['experiment']['description'],
            'dataset': {
                'num_antennas': self.num_antennas,
                'num_sources': self.num_sources,
                'test_samples': len(self.results['CNN_DOA']['predictions'])
            },
            'metrics': self.metrics
        }

        json_path = self.reports_dir / 'comparison_report.json'
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        print(f"     保存: {json_path}")

        # 2. 文本格式报告
        self._generate_text_report()

    def _generate_text_report(self):
        """生成文本格式报告"""
        txt_path = self.reports_dir / 'comparison_report.txt'

        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("DOA估计算法对比报告\n")
            f.write("DOA Estimation Algorithm Comparison Report\n")
            f.write("="*80 + "\n\n")

            f.write(f"实验名称: {self.config['experiment']['name']}\n")
            f.write(f"实验描述: {self.config['experiment']['description']}\n\n")

            f.write("-"*80 + "\n")
            f.write("数据集信息\n")
            f.write("-"*80 + "\n")
            f.write(f"天线数量: {self.num_antennas}\n")
            f.write(f"信号源数量: {self.num_sources}\n")
            f.write(f"测试样本数: {len(self.results['CNN_DOA']['predictions'])}\n\n")

            f.write("-"*80 + "\n")
            f.write("性能指标对比\n")
            f.write("-"*80 + "\n\n")

            # 表格标题
            f.write(f"{'方法':<15} {'RMSE':<12} {'MAE':<12} {'SR@5°':<12} "
                   f"{'SR@3°':<12} {'SR@1°':<12}\n")
            f.write("-"*80 + "\n")

            # 每个方法的指标
            for method_name, metrics in self.metrics.items():
                f.write(f"{method_name:<15} "
                       f"{metrics['RMSE']:<12.4f} "
                       f"{metrics['MAE']:<12.4f} "
                       f"{metrics['Success_Rate_5deg']:<12.2f} "
                       f"{metrics['Success_Rate_3deg']:<12.2f} "
                       f"{metrics['Success_Rate_1deg']:<12.2f}\n")

            f.write("\n" + "-"*80 + "\n")
            f.write("最佳算法\n")
            f.write("-"*80 + "\n")

            # 找出最佳算法
            best_rmse = min(self.metrics.items(), key=lambda x: x[1]['RMSE'])
            best_mae = min(self.metrics.items(), key=lambda x: x[1]['MAE'])
            best_sr5 = max(self.metrics.items(), key=lambda x: x[1]['Success_Rate_5deg'])
            best_sr1 = max(self.metrics.items(), key=lambda x: x[1]['Success_Rate_1deg'])

            f.write(f"最低RMSE: {best_rmse[0]} ({best_rmse[1]['RMSE']:.4f}°)\n")
            f.write(f"最低MAE: {best_mae[0]} ({best_mae[1]['MAE']:.4f}°)\n")
            f.write(f"最高SR@5°: {best_sr5[0]} ({best_sr5[1]['Success_Rate_5deg']:.2f}%)\n")
            f.write(f"最高SR@1°: {best_sr1[0]} ({best_sr1[1]['Success_Rate_1deg']:.2f}%)\n")

            f.write("\n" + "="*80 + "\n")

        print(f"     保存: {txt_path}")

    def run_comparison(self, model):
        """运行完整的对比评估流程"""
        print("\n" + "="*80)
        print("对比评估")
        print("="*80 + "\n")

        # 1. 加载测试数据
        test_data = self.load_test_data()
        self.test_data = test_data  # 保存供绘图使用

        # 2. 加载训练好的模型
        model = self.load_trained_model(model)

        # 3. 评估深度学习模型
        self.evaluate_deep_learning(model, test_data)

        # 4. 评估传统算法
        self.evaluate_traditional_methods(test_data)

        # 5. 计算指标
        self.compute_metrics()
        self.compute_metrics_vs_snr()

        # 6. 生成可视化
        self.generate_visualizations()

        # 7. 生成报告
        self.generate_report()

        print("\n" + "="*80)
        print("对比评估完成!")
        print("="*80 + "\n")

        # 打印主要结果
        self._print_summary()

        return self.results, self.metrics

    def _print_summary(self):
        """打印结果摘要"""
        print("\n性能指标摘要:\n")
        print(f"{'方法':<15} {'RMSE':<12} {'MAE':<12} {'SR@5°':<12}")
        print("-"*50)

        for method_name, metrics in self.metrics.items():
            print(f"{method_name:<15} "
                  f"{metrics['RMSE']:<12.4f} "
                  f"{metrics['MAE']:<12.4f} "
                  f"{metrics['Success_Rate_5deg']:<12.2f}")
