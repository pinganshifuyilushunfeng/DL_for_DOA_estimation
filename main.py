#!/usr/bin/env python3
"""
DOA Estimation Experiment Framework
DOA估计实验框架

一个实验配置文件 = 一次完整的对比实验
"""

import os
import sys
import argparse
import yaml
import importlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def load_experiment_config(config_path):
    """加载实验配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def load_model(config):
    """
    根据配置加载模型

    Args:
        config: 实验配置

    Returns:
        模型实例
    """
    model_file = config['model']['file']
    model_class = config['model']['class']
    model_params = config['model']['params']

    # 动态导入模型文件
    module = importlib.import_module(f'src.models.{model_file}')

    # 获取模型类
    ModelClass = getattr(module, model_class)

    # 创建模型实例
    model = ModelClass(**model_params)

    return model


def run_experiment(config_path, skip_train=False, skip_data=False, only_compare=False):
    """运行实验

    Args:
        config_path: 配置文件路径
        skip_train: 跳过训练步骤
        skip_data: 跳过数据生成步骤
        only_compare: 仅运行对比评估
    """
    config = load_experiment_config(config_path)

    exp_name = config['experiment']['name']
    output_dir = config['experiment']['output_dir']

    print(f"\n{'='*80}")
    print(f"  实验: {exp_name}")
    print(f"  {config['experiment']['description']}")
    print(f"{'='*80}\n")

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f"{output_dir}/models", exist_ok=True)
    os.makedirs(f"{output_dir}/logs", exist_ok=True)
    os.makedirs(f"{output_dir}/figures", exist_ok=True)
    os.makedirs(f"{output_dir}/reports", exist_ok=True)

    if only_compare:
        # 仅运行对比评估
        print("[1/1] 对比评估...")
        compare_methods(config)
    else:
        # 1. 生成数据
        if not skip_data:
            print("[1/3] 生成数据...")
            generate_data(config)
        else:
            print("[1/3] 跳过数据生成（使用已有数据）")

        # 2. 训练模型
        if not skip_train:
            print("\n[2/3] 训练模型...")
            train_model(config)
        else:
            print("\n[2/3] 跳过模型训练（使用已有模型）")

        # 3. 对比评估
        print("\n[3/3] 对比评估...")
        compare_methods(config)

    print(f"\n{'='*80}")
    print(f"✅ 实验完成！")
    print(f"   结果: {output_dir}/")
    print(f"{'='*80}\n")


def generate_data(config):
    """生成数据集"""
    from src.data.generator import DOADataGenerator

    # 转换配置格式
    legacy_config = {
        'data': {
            'num_antennas': config['dataset']['num_antennas'],
            'num_sources': config['dataset']['num_sources'],
            'wavelength': config['dataset']['wavelength'],
            'element_spacing': config['dataset']['element_spacing'],
            'snapshots': config['dataset']['snapshots'],
            'snr_range': config['dataset']['snr']['train']['range'],
            'doa_range': config['dataset']['doa_range'],
            'min_separation': config['dataset']['min_separation'],
            'train_samples': config['dataset']['train_samples'],
            'val_samples': config['dataset']['val_samples'],
            'test_samples': config['dataset']['test_samples'],
            'save_dir': config['dataset']['save_dir'],
            # 🆕 测试集SNR配置（分层采样）
            'test_snr_range': config['dataset']['snr']['test']['range'],
            'test_num_strata': config['dataset']['snr']['test']['num_strata']
        },
        'model': {
            'grid_size': config['model']['params']['grid_size']
        },
        'system': {
            'seed': config['system']['seed']
        }
    }

    generator = DOADataGenerator(legacy_config)

    # 生成数据集
    print(f"   生成训练集 ({config['dataset']['train_samples']} 样本)...")
    generator.generate_dataset('train')

    print(f"   生成验证集 ({config['dataset']['val_samples']} 样本)...")
    generator.generate_dataset('val')

    print(f"   生成测试集 ({config['dataset']['test_samples']} 样本, 分层SNR)...")
    generator.generate_dataset('test')


def train_model(config):
    """训练模型"""
    import torch
    import pickle
    from torch.utils.data import DataLoader
    from src.utils import DOADataset, Trainer

    # 加载模型
    print(f"   加载模型: {config['model']['file']}.{config['model']['class']}")
    model = load_model(config)

    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   参数量: {total_params:,}")

    # 加载数据
    print("   加载训练数据...")
    data_dir = config['dataset']['save_dir']

    with open(f"{data_dir}/train_data.pkl", 'rb') as f:
        train_data = pickle.load(f)
    with open(f"{data_dir}/val_data.pkl", 'rb') as f:
        val_data = pickle.load(f)

    train_dataset = DOADataset(train_data, data_type='covariance')
    val_dataset = DOADataset(val_data, data_type='covariance')

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['system']['num_workers'],
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['system']['num_workers'],
        pin_memory=True
    )

    print(f"   训练样本: {len(train_dataset)}, 验证样本: {len(val_dataset)}")

    # 训练配置
    output_dir = config['experiment']['output_dir']
    training_config = {
        'model_name': config['model']['class'],
        'batch_size': config['training']['batch_size'],
        'num_epochs': config['training']['epochs'],
        'learning_rate': config['training']['learning_rate'],
        'weight_decay': config['training']['weight_decay'],
        'save_dir': f"{output_dir}/models",
        'log_dir': f"{output_dir}/logs",
        'num_sources': config['dataset']['num_sources']
    }

    # 创建训练器并训练
    print(f"   开始训练: {config['training']['epochs']} epochs")
    trainer = Trainer(model, train_loader, val_loader, training_config)
    trainer.train()


def compare_methods(config):
    """对比所有方法"""
    from src.utils.comparator import DOAComparator

    print(f"   深度学习: {config['model']['class']}")
    print(f"   传统算法: ", end="")

    traditional = [alg['name'] for alg in config['comparison']['traditional'] if alg['enabled']]
    print(", ".join(traditional))

    # 加载模型
    model = load_model(config)

    # 创建对比器并运行
    comparator = DOAComparator(config)
    results, metrics = comparator.run_comparison(model)

    return results, metrics


def list_experiments():
    """列出所有可用的实验配置"""
    exp_dir = "configs/experiments"
    if not os.path.exists(exp_dir):
        print("没有找到实验配置目录")
        return

    exp_files = sorted([f for f in os.listdir(exp_dir) if f.endswith('.yaml')])

    if not exp_files:
        print("没有找到实验配置文件")
        return

    print("\n可用的实验配置:\n")
    for i, exp_file in enumerate(exp_files, 1):
        config_path = os.path.join(exp_dir, exp_file)
        try:
            config = load_experiment_config(config_path)
            name = config['experiment']['name']
            desc = config['experiment'].get('description', '')
            model = f"{config['model']['file']}.{config['model']['class']}"

            print(f"  [{i}] {exp_file}")
            print(f"      名称: {name}")
            print(f"      描述: {desc}")
            print(f"      模型: {model}\n")
        except Exception as e:
            print(f"  [{i}] {exp_file} (读取失败: {e})\n")


def main():
    parser = argparse.ArgumentParser(
        description='DOA Estimation Experiment Framework',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 列出所有实验
  python main.py list

  # 运行完整实验（数据生成 + 训练 + 对比）
  python main.py run configs/experiments/exp1_baseline.yaml

  # 只训练模型（跳过数据生成）
  python main.py train configs/experiments/exp1_baseline.yaml

  # 只运行对比评估（使用已训练模型）
  python main.py compare configs/experiments/exp1_baseline.yaml

  # 查看帮助
  python main.py --help
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='命令')

    # run命令 - 运行完整实验
    parser_run = subparsers.add_parser('run', help='运行完整实验（数据生成 + 训练 + 对比）')
    parser_run.add_argument('config', help='实验配置文件路径')
    parser_run.add_argument('--skip-data', action='store_true', help='跳过数据生成')
    parser_run.add_argument('--skip-train', action='store_true', help='跳过模型训练')

    # train命令 - 只训练
    parser_train = subparsers.add_parser('train', help='只训练模型（假设数据已生成）')
    parser_train.add_argument('config', help='实验配置文件路径')

    # compare命令 - 只对比
    parser_compare = subparsers.add_parser('compare', help='只运行对比评估（假设模型已训练）')
    parser_compare.add_argument('config', help='实验配置文件路径')

    # list命令
    subparsers.add_parser('list', help='列出所有可用实验')

    args = parser.parse_args()

    if args.command == 'run':
        run_experiment(args.config,
                      skip_train=args.skip_train,
                      skip_data=args.skip_data)
    elif args.command == 'train':
        # 只训练（假设数据已存在）
        config = load_experiment_config(args.config)
        print(f"\n{'='*80}")
        print(f"  训练模型: {config['experiment']['name']}")
        print(f"{'='*80}\n")
        train_model(config)
        print(f"\n{'='*80}")
        print(f"✅ 训练完成！")
        print(f"{'='*80}\n")
    elif args.command == 'compare':
        # 只对比评估
        run_experiment(args.config, only_compare=True)
    elif args.command == 'list':
        list_experiments()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
