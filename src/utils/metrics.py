"""
评估指标
用于评估DOA估计性能
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def rmse(predictions, targets):
    """
    均方根误差 (Root Mean Square Error)

    Args:
        predictions: 预测的DOA角度
        targets: 真实的DOA角度

    Returns:
        RMSE值
    """
    if isinstance(predictions, list):
        predictions = np.array(predictions)
    if isinstance(targets, list):
        targets = np.array(targets)

    # 确保形状匹配
    if len(predictions.shape) == 1:
        predictions = predictions.reshape(1, -1)
    if len(targets.shape) == 1:
        targets = targets.reshape(1, -1)

    errors = []
    for pred, target in zip(predictions, targets):
        # 使用匈牙利算法进行最优匹配
        cost_matrix = np.abs(pred.reshape(-1, 1) - target.reshape(1, -1))
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        error = np.mean((pred[row_ind] - target[col_ind]) ** 2)
        errors.append(error)

    return np.sqrt(np.mean(errors))


def mae(predictions, targets):
    """
    平均绝对误差 (Mean Absolute Error)

    Args:
        predictions: 预测的DOA角度
        targets: 真实的DOA角度

    Returns:
        MAE值
    """
    if isinstance(predictions, list):
        predictions = np.array(predictions)
    if isinstance(targets, list):
        targets = np.array(targets)

    if len(predictions.shape) == 1:
        predictions = predictions.reshape(1, -1)
    if len(targets.shape) == 1:
        targets = targets.reshape(1, -1)

    errors = []
    for pred, target in zip(predictions, targets):
        cost_matrix = np.abs(pred.reshape(-1, 1) - target.reshape(1, -1))
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        error = np.mean(np.abs(pred[row_ind] - target[col_ind]))
        errors.append(error)

    return np.mean(errors)


def success_rate(predictions, targets, threshold=5.0):
    """
    成功率：估计误差小于阈值的样本比例

    Args:
        predictions: 预测的DOA角度
        targets: 真实的DOA角度
        threshold: 误差阈值（度）

    Returns:
        成功率 (0-1)
    """
    if isinstance(predictions, list):
        predictions = np.array(predictions)
    if isinstance(targets, list):
        targets = np.array(targets)

    if len(predictions.shape) == 1:
        predictions = predictions.reshape(1, -1)
    if len(targets.shape) == 1:
        targets = targets.reshape(1, -1)

    success_count = 0
    total_count = len(predictions)

    for pred, target in zip(predictions, targets):
        cost_matrix = np.abs(pred.reshape(-1, 1) - target.reshape(1, -1))
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        max_error = np.max(np.abs(pred[row_ind] - target[col_ind]))

        if max_error < threshold:
            success_count += 1

    return success_count / total_count


def resolution_probability(predictions, targets, min_separation=10.0):
    """
    分辨概率：正确分辨多个信号源的概率

    Args:
        predictions: 预测的DOA角度
        targets: 真实的DOA角度
        min_separation: 最小角度间隔（度）

    Returns:
        分辨概率 (0-1)
    """
    if isinstance(predictions, list):
        predictions = np.array(predictions)
    if isinstance(targets, list):
        targets = np.array(targets)

    if len(predictions.shape) == 1:
        predictions = predictions.reshape(1, -1)
    if len(targets.shape) == 1:
        targets = targets.reshape(1, -1)

    resolved_count = 0
    total_count = len(predictions)

    for pred, target in zip(predictions, targets):
        # 检查预测的信号源数量
        if len(pred) != len(target):
            continue

        # 检查是否正确分辨
        cost_matrix = np.abs(pred.reshape(-1, 1) - target.reshape(1, -1))
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        # 所有匹配误差都要小于最小间隔的一半
        if np.all(np.abs(pred[row_ind] - target[col_ind]) < min_separation / 2):
            resolved_count += 1

    return resolved_count / total_count


def spectrum_similarity(pred_spectrum, true_spectrum):
    """
    谱相似度（余弦相似度）

    Args:
        pred_spectrum: 预测的谱
        true_spectrum: 真实的谱

    Returns:
        相似度 (0-1)
    """
    if isinstance(pred_spectrum, list):
        pred_spectrum = np.array(pred_spectrum)
    if isinstance(true_spectrum, list):
        true_spectrum = np.array(true_spectrum)

    # 计算余弦相似度
    dot_product = np.sum(pred_spectrum * true_spectrum, axis=-1)
    norm_pred = np.linalg.norm(pred_spectrum, axis=-1)
    norm_true = np.linalg.norm(true_spectrum, axis=-1)

    similarity = dot_product / (norm_pred * norm_true + 1e-10)

    return np.mean(similarity)


def compute_all_metrics(predictions, targets, pred_spectrums=None, true_spectrums=None):
    """
    计算所有评估指标

    Args:
        predictions: 预测的DOA角度
        targets: 真实的DOA角度
        pred_spectrums: 预测的谱（可选）
        true_spectrums: 真实的谱（可选）

    Returns:
        metrics: 指标字典
    """
    metrics = {
        'RMSE': rmse(predictions, targets),
        'MAE': mae(predictions, targets),
        'Success_Rate_5deg': success_rate(predictions, targets, threshold=5.0),
        'Success_Rate_3deg': success_rate(predictions, targets, threshold=3.0),
        'Success_Rate_1deg': success_rate(predictions, targets, threshold=1.0),
        'Resolution_Probability': resolution_probability(predictions, targets),
    }

    if pred_spectrums is not None and true_spectrums is not None:
        metrics['Spectrum_Similarity'] = spectrum_similarity(pred_spectrums, true_spectrums)

    return metrics


def print_metrics(metrics, title="Metrics"):
    """打印评估指标"""
    print(f"\n{'='*50}")
    print(f"{title:^50}")
    print(f"{'='*50}")
    for key, value in metrics.items():
        if 'Rate' in key or 'Probability' in key or 'Similarity' in key:
            print(f"{key:30s}: {value*100:6.2f}%")
        else:
            print(f"{key:30s}: {value:6.3f}°")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    # 测试评估指标
    print("Testing evaluation metrics...")

    # 模拟数据
    targets = np.array([[-30, 20], [-25, 15], [-35, 25]])
    predictions = np.array([[-29, 21], [-24, 16], [-34, 26]])

    metrics = compute_all_metrics(predictions, targets)
    print_metrics(metrics, "Test Metrics")
