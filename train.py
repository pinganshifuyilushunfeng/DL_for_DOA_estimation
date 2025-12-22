"""
训练脚本
用于训练深度学习DOA估计模型
"""

import os
import argparse
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.models import CNN_DOA, DeepCNN_DOA, RNN_DOA, GRU_DOA, Transformer_DOA
from src.utils import DOADataset, compute_all_metrics, print_metrics


class Trainer:
    """训练器类"""

    def __init__(self, model, train_loader, val_loader, config):
        """
        初始化训练器

        Args:
            model: 模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            config: 配置字典
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config

        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        # 损失函数和优化器
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'],
                                   weight_decay=config['weight_decay'])
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )

        # TensorBoard
        self.writer = SummaryWriter(log_dir=config['log_dir'])

        # 历史记录
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_rmse': []
        }

        self.best_val_loss = float('inf')

    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.config['num_epochs']}")

        for batch in pbar:
            x = batch['x'].to(self.device)
            target = batch['spectrum'].to(self.device)

            # 前向传播
            self.optimizer.zero_grad()
            output = self.model(x)

            # 计算损失
            loss = self.criterion(output, target)

            # 反向传播
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            pbar.set_postfix({'loss': total_loss / num_batches})

        avg_loss = total_loss / num_batches
        return avg_loss

    def validate(self):
        """验证"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for batch in self.val_loader:
                x = batch['x'].to(self.device)
                target_spectrum = batch['spectrum'].to(self.device)
                target_doas = batch['doas'].numpy()

                # 前向传播
                output = self.model(x)

                # 计算损失
                loss = self.criterion(output, target_spectrum)
                total_loss += loss.item()
                num_batches += 1

                # 从预测的谱中提取DOA
                pred_doas = self._extract_doas_from_spectrum(output.cpu().numpy())
                all_predictions.extend(pred_doas)
                all_targets.extend(target_doas)

        avg_loss = total_loss / num_batches

        # 计算指标
        metrics = compute_all_metrics(all_predictions, all_targets)

        return avg_loss, metrics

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

    def train(self):
        """完整的训练流程"""
        print(f"\nTraining on device: {self.device}")
        print(f"Model: {self.config['model_name']}")
        print(f"Total parameters: {sum(p.numel() for p in self.model.parameters())}")
        print(f"Trainable parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad)}\n")

        for epoch in range(self.config['num_epochs']):
            # 训练
            train_loss = self.train_epoch(epoch)
            self.history['train_loss'].append(train_loss)

            # 验证
            val_loss, val_metrics = self.validate()
            self.history['val_loss'].append(val_loss)
            self.history['val_rmse'].append(val_metrics['RMSE'])

            # 学习率调度
            self.scheduler.step(val_loss)

            # TensorBoard记录
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('Metrics/RMSE', val_metrics['RMSE'], epoch)
            self.writer.add_scalar('Metrics/MAE', val_metrics['MAE'], epoch)

            # 打印信息
            print(f"\nEpoch {epoch+1}/{self.config['num_epochs']}")
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            print(f"Val RMSE: {val_metrics['RMSE']:.3f}°, Val MAE: {val_metrics['MAE']:.3f}°")

            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint('best_model.pth')
                print(f"✓ Saved best model (val_loss: {val_loss:.4f})")

            # 定期保存检查点
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pth')

        # 保存最终模型
        self.save_checkpoint('final_model.pth')

        # 保存训练历史
        with open(os.path.join(self.config['save_dir'], 'training_history.pkl'), 'wb') as f:
            pickle.dump(self.history, f)

        self.writer.close()
        print("\n✓ Training complete!")

    def save_checkpoint(self, filename):
        """保存检查点"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history,
            'config': self.config
        }
        save_path = os.path.join(self.config['save_dir'], filename)
        torch.save(checkpoint, save_path)


def load_data(data_path, batch_size, data_type='covariance'):
    """加载数据"""
    with open(data_path, 'rb') as f:
        data = pickle.load(f)

    dataset = DOADataset(data, data_type=data_type)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                          num_workers=4, pin_memory=True)

    return dataloader


def main():
    parser = argparse.ArgumentParser(description='Train DOA estimation model')
    parser.add_argument('--model', type=str, default='cnn',
                       choices=['cnn', 'deep_cnn', 'rnn', 'gru', 'transformer'],
                       help='Model type')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    parser.add_argument('--data_dir', type=str, default='./data/processed',
                       help='Data directory')
    parser.add_argument('--save_dir', type=str, default='./results/models',
                       help='Save directory')
    parser.add_argument('--log_dir', type=str, default='./results/logs',
                       help='Log directory')

    args = parser.parse_args()

    # 创建目录
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    # 配置
    config = {
        'model_name': args.model,
        'batch_size': args.batch_size,
        'num_epochs': args.epochs,
        'learning_rate': args.lr,
        'weight_decay': args.weight_decay,
        'save_dir': args.save_dir,
        'log_dir': os.path.join(args.log_dir, args.model)
    }

    # 加载数据
    print("Loading data...")
    data_type = 'covariance' if args.model in ['cnn', 'deep_cnn'] else 'snapshot'

    train_loader = load_data(
        os.path.join(args.data_dir, 'train_data.pkl'),
        args.batch_size,
        data_type
    )
    val_loader = load_data(
        os.path.join(args.data_dir, 'val_data.pkl'),
        args.batch_size,
        data_type
    )

    print(f"✓ Loaded {len(train_loader.dataset)} training samples")
    print(f"✓ Loaded {len(val_loader.dataset)} validation samples")

    # 创建模型
    print(f"\nCreating {args.model} model...")
    if args.model == 'cnn':
        model = CNN_DOA(num_antennas=8, num_sources=2, grid_size=181)
    elif args.model == 'deep_cnn':
        model = DeepCNN_DOA(num_antennas=8, num_sources=2, grid_size=181)
    elif args.model == 'rnn':
        model = RNN_DOA(num_antennas=8, num_sources=2, grid_size=181)
    elif args.model == 'gru':
        model = GRU_DOA(num_antennas=8, num_sources=2, grid_size=181)
    elif args.model == 'transformer':
        model = Transformer_DOA(num_antennas=8, num_sources=2, grid_size=181)
    else:
        raise ValueError(f"Unknown model: {args.model}")

    # 创建训练器
    trainer = Trainer(model, train_loader, val_loader, config)

    # 开始训练
    trainer.train()


if __name__ == "__main__":
    main()
