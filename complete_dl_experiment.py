"""
完成深度学习实验
包括训练、评估和完整报告生成
"""

import os
import sys
import time
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models import CNN_DOA
from src.utils import DOADataset, compute_all_metrics, print_metrics
from src.traditional import MUSIC, ESPRIT, Bartlett, Capon


def check_training_complete():
    """检查训练是否完成"""
    return os.path.exists('results/models/best_model.pth')


def evaluate_dl_model():
    """评估深度学习模型"""
    print("\n" + "="*80)
    print("评估深度学习模型".center(80))
    print("="*80 + "\n")

    # 加载测试数据
    with open('data/processed/test_data.pkl', 'rb') as f:
        test_data = pickle.load(f)

    print(f"✓ 加载了 {len(test_data['doas'])} 个测试样本")

    # 加载模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CNN_DOA(num_antennas=8, num_sources=2, grid_size=181)

    checkpoint = torch.load('results/models/best_model.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    print(f"✓ 模型加载完成，设备: {device}")

    # 准备数据
    dataset = DOADataset(test_data, data_type='covariance')
    dataloader = DataLoader(dataset, batch_size=64, shuffle=False)

    # 预测
    predictions = []
    angles = np.linspace(-90, 90, 181)

    print("\n开始预测...")
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if (i + 1) % 10 == 0:
                print(f"  处理批次 {i+1}/{len(dataloader)}")

            x = batch['x'].to(device)
            output = model(x).cpu().numpy()

            # 从谱中提取DOA
            for spectrum in output:
                peaks = []
                for j in range(1, len(spectrum) - 1):
                    if spectrum[j] > spectrum[j-1] and spectrum[j] > spectrum[j+1]:
                        peaks.append((spectrum[j], angles[j]))

                peaks.sort(reverse=True)
                doas = sorted([angle for _, angle in peaks[:2]])

                while len(doas) < 2:
                    doas.append(0)

                predictions.append(doas[:2])

    print(f"✓ 预测完成")

    # 计算指标
    targets = test_data['doas']
    metrics = compute_all_metrics(predictions, targets)

    print_metrics(metrics, "CNN模型性能")

    return predictions, metrics


def compare_all_methods():
    """对比所有方法"""
    print("\n" + "="*80)
    print("对比所有方法（传统算法 + 深度学习）".center(80))
    print("="*80 + "\n")

    # 加载测试数据
    with open('data/processed/test_data.pkl', 'rb') as f:
        test_data = pickle.load(f)

    # 评估传统算法
    print("评估传统算法...")

    traditional_methods = {
        'MUSIC': MUSIC(num_antennas=8, num_sources=2),
        'ESPRIT': ESPRIT(num_antennas=8, num_sources=2),
        'Bartlett': Bartlett(num_antennas=8),
        'Capon': Capon(num_antennas=8)
    }

    all_results = {}

    for method_name, algorithm in traditional_methods.items():
        print(f"\n  {method_name}...")
        predictions = []

        for i, signal in enumerate(test_data['received_signals']):
            if (i + 1) % 500 == 0:
                print(f"    处理 {i+1}/{len(test_data['received_signals'])} 样本")

            try:
                if method_name == 'ESPRIT':
                    doas = algorithm.estimate_doa(signal)
                else:
                    _, _, doas = algorithm.estimate_doa(signal)

                if len(doas) < 2:
                    doas = list(doas) + [0] * (2 - len(doas))
                elif len(doas) > 2:
                    doas = doas[:2]

                predictions.append(sorted(doas))
            except:
                predictions.append([0, 0])

        metrics = compute_all_metrics(predictions, test_data['doas'])
        all_results[method_name] = metrics
        print(f"    RMSE: {metrics['RMSE']:.3f}°")

    # 评估CNN模型
    print(f"\n  CNN (深度学习)...")
    cnn_predictions, cnn_metrics = evaluate_dl_model()
    all_results['CNN'] = cnn_metrics

    # 打印对比表格
    print("\n" + "="*80)
    print("完整性能对比".center(80))
    print("="*80)
    print(f"\n{'算法':<12} {'RMSE (°)':<12} {'MAE (°)':<12} {'成功率@5°':<15} {'成功率@3°':<15}")
    print("-" * 80)

    for method, metrics in all_results.items():
        print(f"{method:<12} {metrics['RMSE']:<12.3f} {metrics['MAE']:<12.3f} "
              f"{metrics['Success_Rate_5deg']*100:<15.1f} {metrics['Success_Rate_3deg']*100:<15.1f}")

    print("="*80)

    # 保存结果
    with open('results/metrics/complete_evaluation.pkl', 'wb') as f:
        pickle.dump(all_results, f)

    print("\n✓ 结果已保存到: results/metrics/complete_evaluation.pkl")

    return all_results


def generate_final_report(all_results):
    """生成最终实验报告"""

    report = f"""
================================================================================
                    深度学习DOA估计实验 - 完整报告
================================================================================

实验时间：{time.strftime('%Y-%m-%d %H:%M:%S')}

一、实验配置
------------
- 阵元数量：8
- 信号源数量：2
- 快拍数：100
- 训练集：10,000 样本
- 验证集：2,000 样本
- 测试集：2,000 样本
- 训练轮数：50
- 批大小：64
- 学习率：0.001

二、实验结果
------------

### 性能对比表

| 算法       | RMSE (°) | MAE (°)  | 成功率@5° | 成功率@3° | 成功率@1° |
|-----------|----------|----------|-----------|-----------|-----------|
"""

    for method, metrics in all_results.items():
        method_type = "深度学习" if method == "CNN" else "传统"
        report += f"| {method:<10} | {metrics['RMSE']:>8.3f} | {metrics['MAE']:>8.3f} | "
        report += f"{metrics['Success_Rate_5deg']*100:>9.1f}% | "
        report += f"{metrics['Success_Rate_3deg']*100:>9.1f}% | "
        report += f"{metrics['Success_Rate_1deg']*100:>9.1f}% | ({method_type})\n"

    report += """

### 关键发现

1. 最佳算法排名（按RMSE）：
"""

    sorted_results = sorted(all_results.items(), key=lambda x: x[1]['RMSE'])
    for i, (method, metrics) in enumerate(sorted_results, 1):
        report += f"   {i}. {method}: {metrics['RMSE']:.3f}°\n"

    cnn_rmse = all_results['CNN']['RMSE']
    music_rmse = all_results['MUSIC']['RMSE']
    improvement = (music_rmse - cnn_rmse) / music_rmse * 100

    report += f"""

2. CNN vs 传统方法对比：
   - CNN RMSE: {cnn_rmse:.3f}°
   - MUSIC RMSE: {music_rmse:.3f}°
   - CNN相比MUSIC改进: {improvement:.1f}%

3. 成功率分析：
   - CNN @5°成功率: {all_results['CNN']['Success_Rate_5deg']*100:.1f}%
   - CNN @3°成功率: {all_results['CNN']['Success_Rate_3deg']*100:.1f}%
   - CNN @1°成功率: {all_results['CNN']['Success_Rate_1deg']*100:.1f}%

三、结论
--------

"""

    if cnn_rmse < music_rmse:
        report += f"""CNN深度学习模型在本实验中表现优异：
- 相比MUSIC算法提升了{improvement:.1f}%
- 达到了{all_results['CNN']['Success_Rate_5deg']*100:.1f}%的成功率（@5°）
- 证明了深度学习在DOA估计任务中的有效性

建议：
1. 深度学习模型适合大规模部署场景
2. 可以继续优化网络结构提升性能
3. 考虑使用更多训练数据进一步提升精度
"""
    else:
        report += f"""传统算法在本实验中仍具优势：
- MUSIC算法RMSE: {music_rmse:.3f}°，优于CNN的{cnn_rmse:.3f}°
- 传统算法无需训练，即插即用
- 在小样本场景下更加实用

建议：
1. 增加训练数据量
2. 优化网络架构
3. 尝试数据增强技术
"""

    report += """

四、未来工作
------------
1. 尝试更深的网络结构（RNN、Transformer）
2. 在不同SNR条件下测试
3. 测试少快拍场景
4. 探索混合方法（传统+深度学习）

================================================================================
实验完成
================================================================================
"""

    # 保存报告
    with open('results/深度学习实验报告.txt', 'w', encoding='utf-8') as f:
        f.write(report)

    print(report)
    print("\n✓ 报告已保存到: results/深度学习实验报告.txt")


def main():
    """主函数"""

    print("\n" + "█"*80)
    print("深度学习DOA估计完整实验".center(80))
    print("█"*80 + "\n")

    # 检查训练是否完成
    if not check_training_complete():
        print("⚠ 训练尚未完成，请等待训练结束...")
        print("   训练日志: results/cnn_training.log")
        return

    try:
        # 评估和对比
        all_results = compare_all_methods()

        # 生成报告
        generate_final_report(all_results)

        print("\n" + "█"*80)
        print("深度学习实验全部完成！".center(80))
        print("█"*80 + "\n")

        print("生成的文件：")
        print("  📊 results/metrics/complete_evaluation.pkl - 完整评估数据")
        print("  📄 results/深度学习实验报告.txt - 详细实验报告")
        print("  🤖 results/models/best_model.pth - 训练好的模型")
        print("  📈 results/cnn_training.log - 训练日志\n")

    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
