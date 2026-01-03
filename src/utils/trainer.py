"""
训练器类
用于训练深度学习DOA估计模型
"""

import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .metrics import compute_all_metrics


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
        self.device = torch.device('cuda:2' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        # 损失函数和优化器
        # 使用BCEWithLogitsLoss进行二分类，每个grid点独立判断是否有信号源
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'],
                                   weight_decay=config['weight_decay'])
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )

        # TensorBoard
        os.makedirs(config['log_dir'], exist_ok=True)
        self.writer = SummaryWriter(log_dir=config['log_dir'])

        # 历史记录
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_rmse': []
        }

        self.best_val_loss = float('inf')
        self.num_sources = config.get('num_sources', 2)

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

    def _extract_doas_from_spectrum(self, logits):
        """从logits中提取DOA角度"""
        # 将logits转换为概率
        import torch.nn.functional as F_func
        probs = torch.sigmoid(torch.from_numpy(logits)).numpy()

        angles = np.linspace(-90, 90, logits.shape[1])
        doas_list = []

        for prob in probs:
            # 找到概率超过阈值的点（或找峰值）
            # 方法1: 找峰值
            peaks = []
            for i in range(1, len(prob) - 1):
                if prob[i] > prob[i-1] and prob[i] > prob[i+1]:
                    peaks.append((prob[i], angles[i]))

            # 取最大的num_sources个峰
            peaks.sort(reverse=True)
            doas = sorted([angle for _, angle in peaks[:self.num_sources]])

            # 如果峰值不足，用0填充
            while len(doas) < self.num_sources:
                doas.append(0)

            doas_list.append(doas[:self.num_sources])

        return doas_list

    def train(self):
        """完整的训练流程"""
        print(f"\n   训练设备: {self.device}")
        print(f"   模型: {self.config['model_name']}")
        print(f"   总参数量: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"   可训练参数: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}\n")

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
            print(f"   Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            print(f"   Val RMSE: {val_metrics['RMSE']:.3f}°, Val MAE: {val_metrics['MAE']:.3f}°")

            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint('best_model.pth')
                print(f"   ✓ 保存最佳模型 (val_loss: {val_loss:.4f})")

            # 定期保存检查点
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pth')

        # 保存最终模型
        self.save_checkpoint('final_model.pth')

        # 保存训练历史
        with open(os.path.join(self.config['save_dir'], 'training_history.pkl'), 'wb') as f:
            pickle.dump(self.history, f)

        self.writer.close()
        print("\n   ✓ 训练完成!")

    def save_checkpoint(self, filename):
        """保存检查点"""
        os.makedirs(self.config['save_dir'], exist_ok=True)
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history,
            'config': self.config
        }
        save_path = os.path.join(self.config['save_dir'], filename)
        torch.save(checkpoint, save_path)
