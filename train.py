"""
Training Script for NutriLens
Implements training loop with early stopping and learning rate scheduling
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import yaml
import argparse
import os
from tqdm import tqdm
import numpy as np

# NutriLens imports
from nutrilens.models.nutrilens import NutriLens
from nutrilens.models.losses import NutriLensLoss
from nutrilens.data.loaders.dataset import create_dataloaders
from nutrilens.utils.metrics import NutritionMetrics, ComputationalEfficiencyMetrics
from nutrilens.interpretability.explainer import InterpretabilityModule


class Trainer:
    """
    Trainer class for NutriLens model
    """

    def __init__(self, config_path: str):
        """
        Initialize trainer

        Args:
            config_path: Path to configuration YAML file
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        # Set device
        self.device = torch.device(
            self.config['hardware']['device']
            if torch.cuda.is_available() else 'cpu'
        )
        print(f"Using device: {self.device}")

        # Create model
        print("Creating NutriLens model...")
        self.model = NutriLens(self.config).to(self.device)

        # Print model info
        param_counter = ComputationalEfficiencyMetrics()
        param_info = param_counter.count_parameters(self.model)
        print(f"Model parameters: {param_info['total_millions']:.2f}M "
              f"({param_info['trainable_millions']:.2f}M trainable)")

        # Create loss function
        self.criterion = NutriLensLoss(self.config)

        # Create optimizer
        self.optimizer = self._create_optimizer()

        # Create learning rate scheduler
        self.scheduler = self._create_scheduler()

        # Create dataloaders
        print("Loading datasets...")
        dataset_name = self.config.get('dataset', 'gnd')
        self.train_loader, self.val_loader = create_dataloaders(
            self.config, dataset_name
        )
        print(f"Train samples: {len(self.train_loader.dataset)}")
        print(f"Val samples: {len(self.val_loader.dataset)}")

        # Create metrics
        self.train_metrics = NutritionMetrics()
        self.val_metrics = NutritionMetrics()

        # Create interpretability module
        self.interp_module = InterpretabilityModule(self.config)

        # Setup logging
        self.writer = None
        if self.config['logging']['use_tensorboard']:
            log_dir = self.config['logging']['log_dir']
            os.makedirs(log_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir)

        # Early stopping
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.patience = self.config['training']['early_stopping']['patience']

        # Checkpoint directory
        self.checkpoint_dir = self.config['logging']['checkpoint_dir']
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        # Training state
        self.current_epoch = 0
        self.global_step = 0

    def _create_optimizer(self):
        """Create optimizer"""
        optimizer_config = self.config['training']['optimizer']
        lr = self.config['training']['learning_rate']
        weight_decay = self.config['training']['weight_decay']

        if optimizer_config['type'].lower() == 'adam':
            optimizer = optim.Adam(
                self.model.parameters(),
                lr=lr,
                betas=(optimizer_config['beta1'], optimizer_config['beta2']),
                weight_decay=weight_decay
            )
        elif optimizer_config['type'].lower() == 'adamw':
            optimizer = optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_config['type']}")

        return optimizer

    def _create_scheduler(self):
        """Create learning rate scheduler"""
        scheduler_config = self.config['training']['scheduler']

        if scheduler_config['type'].lower() == 'exponential':
            # Exponential decay: lr_t = lr_0 * (decay_factor)^(epoch/decay_epochs)
            decay_factor = scheduler_config['decay_factor']
            decay_epochs = scheduler_config['decay_epochs']

            def lr_lambda(epoch):
                return decay_factor ** (epoch / decay_epochs)

            scheduler = optim.lr_scheduler.LambdaLR(
                self.optimizer, lr_lambda=lr_lambda
            )
        elif scheduler_config['type'].lower() == 'step':
            scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=scheduler_config.get('step_size', 30),
                gamma=scheduler_config.get('gamma', 0.1)
            )
        else:
            scheduler = None

        return scheduler

    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        self.train_metrics.reset()

        total_loss = 0.0
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")

        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            image = batch['image'].to(self.device)
            text_ids = batch['text_ids'].to(self.device)
            text_mask = batch['text_mask'].to(self.device)
            demographic = batch['demographic'].to(self.device)

            targets = {
                'nutrients': batch['nutrients'].to(self.device),
                'deficiencies': batch['deficiencies'].to(self.device)
            }

            # Forward pass
            outputs = self.model(image, text_ids, text_mask, demographic)

            # Compute loss
            predictions = {
                'nutrients': outputs['nutrients'],
                'deficiencies': outputs['deficiencies']
            }

            # Get encoder features for attention-based losses
            encoder_features = outputs.get('encoder_features', [])

            loss_dict = self.criterion(
                predictions, targets,
                attention_weights=encoder_features
            )

            loss = loss_dict['total']

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Update metrics
            total_loss += loss.item()
            self.train_metrics.update(predictions, targets)

            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'lr': f"{self.optimizer.param_groups[0]['lr']:.6f}"
            })

            # Log to tensorboard
            if self.writer and batch_idx % self.config['logging']['log_frequency'] == 0:
                self.writer.add_scalar('train/batch_loss', loss.item(), self.global_step)
                for key, value in loss_dict.items():
                    if key != 'total':
                        self.writer.add_scalar(f'train/{key}_loss', value.item(),
                                             self.global_step)

            self.global_step += 1

        # Compute epoch metrics
        avg_loss = total_loss / len(self.train_loader)
        metrics = self.train_metrics.compute()

        return avg_loss, metrics

    @torch.no_grad()
    def validate(self):
        """Validate model"""
        self.model.eval()
        self.val_metrics.reset()

        total_loss = 0.0

        for batch in tqdm(self.val_loader, desc="Validation"):
            # Move batch to device
            image = batch['image'].to(self.device)
            text_ids = batch['text_ids'].to(self.device)
            text_mask = batch['text_mask'].to(self.device)
            demographic = batch['demographic'].to(self.device)

            targets = {
                'nutrients': batch['nutrients'].to(self.device),
                'deficiencies': batch['deficiencies'].to(self.device)
            }

            # Forward pass
            outputs = self.model(image, text_ids, text_mask, demographic)

            # Compute loss
            predictions = {
                'nutrients': outputs['nutrients'],
                'deficiencies': outputs['deficiencies']
            }

            encoder_features = outputs.get('encoder_features', [])

            loss_dict = self.criterion(
                predictions, targets,
                attention_weights=encoder_features
            )

            loss = loss_dict['total']
            total_loss += loss.item()

            # Update metrics
            self.val_metrics.update(predictions, targets)

        # Compute metrics
        avg_loss = total_loss / len(self.val_loader)
        metrics = self.val_metrics.compute()

        return avg_loss, metrics

    def save_checkpoint(self, filename: str):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }

        checkpoint_path = os.path.join(self.checkpoint_dir, filename)
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']

        print(f"Checkpoint loaded: {checkpoint_path}")

    def train(self):
        """Main training loop"""
        print("\nStarting training...")
        print("=" * 80)

        num_epochs = self.config['training']['num_epochs']

        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch

            # Train
            train_loss, train_metrics = self.train_epoch()

            # Validate
            val_loss, val_metrics = self.validate()

            # Print metrics
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            print(f"Train MAE: {train_metrics['mae_calories']:.2f} kcal | "
                  f"Val MAE: {val_metrics['mae_calories']:.2f} kcal")
            print(f"Train R²: {train_metrics['r2_overall']:.4f} | "
                  f"Val R²: {val_metrics['r2_overall']:.4f}")
            print(f"Train F1: {train_metrics['f1_score']:.4f} | "
                  f"Val F1: {val_metrics['f1_score']:.4f}")
            print(f"USDA Alignment: {val_metrics['usda_alignment']:.4f}")

            # Log to tensorboard
            if self.writer:
                self.writer.add_scalar('epoch/train_loss', train_loss, epoch)
                self.writer.add_scalar('epoch/val_loss', val_loss, epoch)
                self.writer.add_scalar('epoch/val_mae', val_metrics['mae_calories'], epoch)
                self.writer.add_scalar('epoch/val_r2', val_metrics['r2_overall'], epoch)
                self.writer.add_scalar('epoch/val_f1', val_metrics['f1_score'], epoch)
                self.writer.add_scalar('epoch/usda_alignment',
                                     val_metrics['usda_alignment'], epoch)
                self.writer.add_scalar('epoch/learning_rate',
                                     self.optimizer.param_groups[0]['lr'], epoch)

            # Learning rate scheduling
            if self.scheduler:
                self.scheduler.step()

            # Save checkpoint
            if (epoch + 1) % self.config['logging']['save_frequency'] == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch + 1}.pth')

            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self.save_checkpoint('best_model.pth')
                print(f"✓ New best model saved (val_loss: {val_loss:.4f})")
            else:
                self.patience_counter += 1

            # Early stopping
            if self.patience_counter >= self.patience:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break

        print("\n" + "=" * 80)
        print("Training completed!")

        # Save final model
        self.save_checkpoint('final_model.pth')

        # Close tensorboard writer
        if self.writer:
            self.writer.close()


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Train NutriLens model')
    parser.add_argument('--config', type=str, default='nutrilens/configs/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')

    args = parser.parse_args()

    # Create trainer
    trainer = Trainer(args.config)

    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Start training
    trainer.train()


if __name__ == "__main__":
    main()
