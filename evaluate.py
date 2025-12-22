"""
评估脚本
评估深度学习和传统算法的性能
"""

import os
import argparse
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models import CNN_DOA, DeepCNN_DOA, RNN_DOA, GRU_DOA, Transformer_DOA
from src.traditional import MUSIC, ESPRIT, Bartlett, Capon
from src.utils import DOADataset, compute_all_metrics, print_metrics


class Evaluator:
    """评估器类"""

    def __init__(self, test_data_path, device='cuda'):
        """
        初始化评估器

        Args:
            test_data_path: 测试数据路径
            device: 计算设备
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # 加载测试数据
        with open(test_data_path, 'rb') as f:
            self.test_data = pickle.load(f)

        print(f"✓ Loaded {len(self.test_data['doas'])} test samples")

    def evaluate_dl_model(self, model_path, model_type='cnn'):
        """
        评估深度学习模型

        Args:
            model_path: 模型路径
            model_type: 模型类型

        Returns:
            predictions: 预测的DOA
            metrics: 评估指标
        """
        print(f"\nEvaluating {model_type.upper()} model...")

        # 加载模型
        if model_type == 'cnn':
            model = CNN_DOA(num_antennas=8, num_sources=2, grid_size=181)
        elif model_type == 'deep_cnn':
            model = DeepCNN_DOA(num_antennas=8, num_sources=2, grid_size=181)
        elif model_type == 'rnn':
            model = RNN_DOA(num_antennas=8, num_sources=2, grid_size=181)
        elif model_type == 'gru':
            model = GRU_DOA(num_antennas=8, num_sources=2, grid_size=181)
        elif model_type == 'transformer':
            model = Transformer_DOA(num_antennas=8, num_sources=2, grid_size=181)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()

        # 准备数据
        data_type = 'covariance' if model_type in ['cnn', 'deep_cnn'] else 'snapshot'
        dataset = DOADataset(self.test_data, data_type=data_type)
        dataloader = DataLoader(dataset, batch_size=64, shuffle=False)

        # 预测
        predictions = []
        pred_spectrums = []

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Predicting"):
                x = batch['x'].to(self.device)
                output = model(x)

                # 从谱中提取DOA
                spectrum = output.cpu().numpy()
                doas = self._extract_doas_from_spectrum(spectrum)

                predictions.extend(doas)
                pred_spectrums.append(spectrum)

        pred_spectrums = np.vstack(pred_spectrums)

        # 计算指标
        targets = self.test_data['doas']
        metrics = compute_all_metrics(predictions, targets, pred_spectrums,
                                     self.test_data['spectrums'])

        return np.array(predictions), metrics

    def evaluate_traditional_method(self, method_name='music'):
        """
        评估传统方法

        Args:
            method_name: 方法名称

        Returns:
            predictions: 预测的DOA
            metrics: 评估指标
        """
        print(f"\nEvaluating {method_name.upper()} algorithm...")

        # 创建算法实例
        if method_name == 'music':
            algorithm = MUSIC(num_antennas=8, num_sources=2)
        elif method_name == 'esprit':
            algorithm = ESPRIT(num_antennas=8, num_sources=2)
        elif method_name == 'bartlett':
            algorithm = Bartlett(num_antennas=8)
        elif method_name == 'capon':
            algorithm = Capon(num_antennas=8)
        else:
            raise ValueError(f"Unknown method: {method_name}")

        # 预测
        predictions = []
        pred_spectrums = []

        for i in tqdm(range(len(self.test_data['doas'])), desc="Processing"):
            received_signal = self.test_data['received_signals'][i]

            if method_name == 'esprit':
                # ESPRIT不输出谱
                doas = algorithm.estimate_doa(received_signal)
                predictions.append(doas)
                # 使用空谱占位
                pred_spectrums.append(np.zeros(181))
            else:
                spectrum, angles, doas = algorithm.estimate_doa(received_signal)
                predictions.append(doas)
                pred_spectrums.append(spectrum)

        pred_spectrums = np.array(pred_spectrums)

        # 计算指标
        targets = self.test_data['doas']

        if method_name == 'esprit':
            metrics = compute_all_metrics(predictions, targets)
        else:
            metrics = compute_all_metrics(predictions, targets, pred_spectrums,
                                        self.test_data['spectrums'])

        return np.array(predictions), metrics

    def _extract_doas_from_spectrum(self, spectrums, num_sources=2):
        """从谱中提取DOA角度"""
        angles = np.linspace(-90, 90, spectrums.shape[1])
        doas_list = []

        for spectrum in spectrums:
            # 找到峰值
            peaks = []
            for i in range(1, len(spectrum) - 1):
                if spectrum[i] > spectrum[i-1] and spectrum[i] > spectrum[i+1]:
                    peaks.append((spectrum[i], angles[i]))

            # 取最大的num_sources个峰
            peaks.sort(reverse=True)
            doas = sorted([angle for _, angle in peaks[:num_sources]])

            # 如果峰值不足，用0填充
            while len(doas) < num_sources:
                doas.append(0)

            doas_list.append(doas[:num_sources])

        return doas_list


def main():
    parser = argparse.ArgumentParser(description='Evaluate DOA estimation models')
    parser.add_argument('--model', type=str, default='all',
                       choices=['all', 'cnn', 'deep_cnn', 'rnn', 'gru', 'transformer',
                               'music', 'esprit', 'bartlett', 'capon'],
                       help='Model to evaluate')
    parser.add_argument('--data_path', type=str, default='./data/processed/test_data.pkl',
                       help='Test data path')
    parser.add_argument('--model_dir', type=str, default='./results/models',
                       help='Model directory')
    parser.add_argument('--output_dir', type=str, default='./results/metrics',
                       help='Output directory')

    args = parser.parse_args()

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 创建评估器
    evaluator = Evaluator(args.data_path)

    results = {}

    if args.model == 'all':
        # 评估所有模型
        models_to_eval = ['cnn', 'music', 'esprit', 'bartlett', 'capon']
    elif args.model in ['cnn', 'deep_cnn', 'rnn', 'gru', 'transformer']:
        models_to_eval = [args.model]
    else:
        models_to_eval = [args.model]

    # 评估每个模型
    for model_name in models_to_eval:
        try:
            if model_name in ['cnn', 'deep_cnn', 'rnn', 'gru', 'transformer']:
                # 深度学习模型
                model_path = os.path.join(args.model_dir, f'{model_name}_best_model.pth')
                if not os.path.exists(model_path):
                    # 尝试使用默认路径
                    model_path = os.path.join(args.model_dir, 'best_model.pth')

                if os.path.exists(model_path):
                    predictions, metrics = evaluator.evaluate_dl_model(model_path, model_name)
                    results[model_name.upper()] = {
                        'predictions': predictions,
                        'metrics': metrics
                    }
                    print_metrics(metrics, f"{model_name.upper()} Results")
                else:
                    print(f"⚠ Model file not found: {model_path}")
            else:
                # 传统算法
                predictions, metrics = evaluator.evaluate_traditional_method(model_name)
                results[model_name.upper()] = {
                    'predictions': predictions,
                    'metrics': metrics
                }
                print_metrics(metrics, f"{model_name.upper()} Results")

        except Exception as e:
            print(f"✗ Error evaluating {model_name}: {e}")
            import traceback
            traceback.print_exc()

    # 保存结果
    if results:
        output_path = os.path.join(args.output_dir, 'evaluation_results.pkl')
        with open(output_path, 'wb') as f:
            pickle.dump(results, f)
        print(f"\n✓ Results saved to {output_path}")

        # 打印对比摘要
        print("\n" + "="*70)
        print("COMPARISON SUMMARY".center(70))
        print("="*70)
        print(f"{'Method':<15} {'RMSE':<10} {'MAE':<10} {'Success@5°':<15} {'Resolution':<15}")
        print("-"*70)

        for method, data in results.items():
            metrics = data['metrics']
            print(f"{method:<15} "
                  f"{metrics['RMSE']:>8.3f}°  "
                  f"{metrics['MAE']:>8.3f}°  "
                  f"{metrics['Success_Rate_5deg']*100:>12.1f}%  "
                  f"{metrics['Resolution_Probability']*100:>12.1f}%")

        print("="*70)


if __name__ == "__main__":
    main()
