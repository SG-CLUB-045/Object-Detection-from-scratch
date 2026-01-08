"""
Training script for object detection model
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.cuda.amp import autocast, GradScaler
from pathlib import Path
import argparse
from tqdm import tqdm
import os
import logging
import matplotlib.pyplot as plt
from typing import Tuple, Optional
import yaml

from src.model import create_model
from src.dataset import create_dataloaders
from src.utils import calculate_iou

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Try to import wandb (optional)
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    logger.warning("wandb not available. Install with: pip install wandb")


class DetectionLoss(nn.Module):
    """
    Combined loss for object detection.
    - Smooth L1 Loss for bounding boxes
    - Cross Entropy Loss for classification
    """
    
    def __init__(self, bbox_weight: float = 1.0, class_weight: float = 1.0):
        super(DetectionLoss, self).__init__()
        self.bbox_weight = bbox_weight
        self.class_weight = class_weight
        # Use reduction='sum' then divide by number of objects for proper averaging
        self.bbox_loss_fn = nn.SmoothL1Loss(reduction='sum')
        self.class_loss_fn = nn.CrossEntropyLoss(reduction='sum')
    
    def forward(
        self,
        pred_bboxes: torch.Tensor,
        pred_classes: torch.Tensor,
        target_boxes: list,
        target_labels: list
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        
        batch_size = pred_bboxes.size(0)
        device = pred_bboxes.device
        
        total_bbox_loss = 0.0
        total_class_loss = 0.0
        num_valid_samples = 0
        
        for b in range(batch_size):
            target_boxes_b = target_boxes[b] 
            target_labels_b = target_labels[b] 
            
            if len(target_boxes_b) == 0:
                bg_logits = pred_classes[b, 0:1, :]  
                bg_target = torch.full((1,), 3, dtype=torch.long, device=device)  
                class_loss = self.class_loss_fn(bg_logits, bg_target)
                total_class_loss += class_loss
                num_valid_samples += 1
                continue
            
            num_objects = len(target_boxes_b)
            num_valid_samples += 1
            
            max_detections = pred_bboxes.size(1)
            
            if num_objects > max_detections:
                target_boxes_b = target_boxes_b[:max_detections]
                target_labels_b = target_labels_b[:max_detections]
                num_objects = max_detections
            
            pred_boxes_b = pred_bboxes[b, :num_objects]  
            pred_classes_b = pred_classes[b, :num_objects]  
            
            target_boxes_tensor = target_boxes_b.to(device)
            bbox_loss = self.bbox_loss_fn(pred_boxes_b, target_boxes_tensor)
            total_bbox_loss += bbox_loss
            
            target_labels_tensor = target_labels_b.to(device)
            class_loss = self.class_loss_fn(pred_classes_b, target_labels_tensor)
            total_class_loss += class_loss
            
            if num_objects < max_detections:
                remaining_preds = pred_classes[b, num_objects:]  
                bg_targets = torch.full(
                    (max_detections - num_objects,), 
                    3, 
                    dtype=torch.long, 
                    device=device
                )
                bg_class_loss = self.class_loss_fn(remaining_preds, bg_targets)
                total_class_loss += bg_class_loss
        
        if num_valid_samples > 0:
            avg_bbox_loss = total_bbox_loss / num_valid_samples
            avg_class_loss = total_class_loss / num_valid_samples
        else:
            avg_bbox_loss = torch.tensor(0.0, device=device)
            avg_class_loss = torch.tensor(0.0, device=device)
        
        total_loss = self.bbox_weight * avg_bbox_loss + self.class_weight * avg_class_loss
        
        return total_loss, avg_bbox_loss, avg_class_loss


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    scaler: Optional[GradScaler] = None,
    use_amp: bool = False,
    max_grad_norm: float = 1.0
) -> dict:
    model.train()
    running_loss = 0.0
    running_bbox_loss = 0.0
    running_class_loss = 0.0
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Train]')
    for batch_idx, batch in enumerate(pbar):
        images = batch['images'].to(device)
        boxes = batch['boxes']
        labels = batch['labels']
        
        optimizer.zero_grad()
        
        try:
            # Mixed precision training
            if use_amp and scaler is not None:
                with autocast():
                    pred_bboxes, pred_classes = model(images)
                    loss, bbox_loss, class_loss = criterion(
                        pred_bboxes, pred_classes, boxes, labels
                    )
                
                scaler.scale(loss).backward()
                # Gradient clipping
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                pred_bboxes, pred_classes = model(images)
                loss, bbox_loss, class_loss = criterion(
                    pred_bboxes, pred_classes, boxes, labels
                )
                loss.backward()
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                optimizer.step()
            
            running_loss += loss.item()
            running_bbox_loss += bbox_loss.item()
            running_class_loss += class_loss.item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'bbox': f'{bbox_loss.item():.4f}',
                'cls': f'{class_loss.item():.4f}'
            })
        except RuntimeError as e:
            logger.error(f"Error in training step {batch_idx}: {e}")
            optimizer.zero_grad()
            continue
    
    return {
        'loss': running_loss / len(dataloader),
        'bbox_loss': running_bbox_loss / len(dataloader),
        'class_loss': running_class_loss / len(dataloader)
    }


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int
) -> dict:
    model.eval()
    running_loss = 0.0
    running_bbox_loss = 0.0
    running_class_loss = 0.0
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Val]')
        for batch in pbar:
            images = batch['images'].to(device)
            boxes = batch['boxes']
            labels = batch['labels']
            
            pred_bboxes, pred_classes = model(images)
            
            loss, bbox_loss, class_loss = criterion(
                pred_bboxes, pred_classes, boxes, labels
            )
            
            running_loss += loss.item()
            running_bbox_loss += bbox_loss.item()
            running_class_loss += class_loss.item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'bbox': f'{bbox_loss.item():.4f}',
                'cls': f'{class_loss.item():.4f}'
            })
    
    return {
        'loss': running_loss / len(dataloader),
        'bbox_loss': running_bbox_loss / len(dataloader),
        'class_loss': running_class_loss / len(dataloader)
    }


def save_training_curves(train_losses, val_losses, checkpoint_dir, epoch):
    """Save training curve visualization"""
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss', color='blue')
    plt.plot(val_losses, label='Val Loss', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(train_losses, label='Train Loss', color='blue')
    plt.plot(val_losses, label='Val Loss', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (Log Scale)')
    plt.title('Training and Validation Loss (Log Scale)')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(checkpoint_dir / 'training_curves.png', dpi=150, bbox_inches='tight')
    plt.close()


def cleanup_old_checkpoints(checkpoint_dir, max_checkpoints=5):
    """Keep only the last N checkpoints"""
    checkpoint_files = sorted(checkpoint_dir.glob('checkpoint_epoch_*.pth'))
    if len(checkpoint_files) > max_checkpoints:
        for old_ckpt in checkpoint_files[:-max_checkpoints]:
            old_ckpt.unlink()
            logger.info(f"Removed old checkpoint: {old_ckpt.name}")


def main():
    parser = argparse.ArgumentParser(description='Train object detection model')
    parser.add_argument('--data_dir', type=str, default='data/voc2007',
                        help='Path to VOC2007 dataset')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size (default: 8)')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs (default: 50)')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate (default: 1e-3)')
    parser.add_argument('--input_size', type=int, default=224,
                        help='Input image size (default: 224)')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='Number of data loading workers (default: 0)')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config YAML file (optional)')
    parser.add_argument('--use_wandb', action='store_true',
                        help='Use Weights & Biases for experiment tracking')
    parser.add_argument('--wandb_project', type=str, default='object-detection-voc2007',
                        help='W&B project name')
    parser.add_argument('--wandb_name', type=str, default=None,
                        help='W&B run name')
    parser.add_argument('--use_amp', action='store_true',
                        help='Use mixed precision training (GPU only)')
    parser.add_argument('--max_grad_norm', type=float, default=1.0,
                        help='Maximum gradient norm for clipping (default: 1.0)')
    parser.add_argument('--lr_patience', type=int, default=5,
                        help='Patience for LR scheduler (default: 5)')
    parser.add_argument('--lr_factor', type=float, default=0.5,
                        help='LR reduction factor (default: 0.5)')
    parser.add_argument('--early_stopping_patience', type=int, default=10,
                        help='Early stopping patience (default: 10, 0 to disable)')
    parser.add_argument('--eval_map_every', type=int, default=10,
                        help='Evaluate mAP every N epochs (default: 10, 0 to disable)')
    parser.add_argument('--save_curves_every', type=int, default=5,
                        help='Save training curves every N epochs (default: 5)')
    parser.add_argument('--max_checkpoints', type=int, default=5,
                        help='Maximum number of checkpoints to keep (default: 5)')
    
    args = parser.parse_args()
    
    # Load config file if provided
    if args.config and Path(args.config).exists():
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
            # Override args with config values (handle nested structure)
            if 'training' in config:
                for key, value in config['training'].items():
                    if hasattr(args, key):
                        setattr(args, key, value)
            if 'data' in config:
                for key, value in config['data'].items():
                    if hasattr(args, key):
                        setattr(args, key, value)
            if 'improvements' in config:
                for key, value in config['improvements'].items():
                    if hasattr(args, key):
                        setattr(args, key, value)
            if 'wandb' in config:
                for key, value in config['wandb'].items():
                    if hasattr(args, key) and value is not None:
                        setattr(args, key, value)
            if 'checkpoint' in config:
                for key, value in config['checkpoint'].items():
                    if hasattr(args, key) and value is not None:
                        setattr(args, key, value)
        logger.info(f"Loaded config from {args.config}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')
    
    # Initialize wandb if requested
    if args.use_wandb and WANDB_AVAILABLE:
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_name,
            config={
                "batch_size": args.batch_size,
                "learning_rate": args.lr,
                "epochs": args.epochs,
                "input_size": args.input_size,
                "model": "custom_cnn",
                "optimizer": "Adam",
                "use_amp": args.use_amp,
                "max_grad_norm": args.max_grad_norm,
                "lr_patience": args.lr_patience,
                "early_stopping_patience": args.early_stopping_patience
            }
        )
        logger.info("Initialized Weights & Biases tracking")
    elif args.use_wandb and not WANDB_AVAILABLE:
        logger.warning("wandb requested but not available. Continuing without it.")
    
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(exist_ok=True)
    
    logger.info('Loading dataset...')
    voc_dir = Path(args.data_dir)
    train_loader, val_loader, test_loader = create_dataloaders(
        voc_dir=voc_dir,
        batch_size=args.batch_size,
        input_size=args.input_size,
        num_workers=args.num_workers
    )
    
    logger.info('Creating model...')
    model = create_model(num_classes=3, input_size=args.input_size)
    model = model.to(device)
    
    criterion = DetectionLoss(bbox_weight=1.0, class_weight=1.0)
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Learning rate scheduler
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=args.lr_factor,
        patience=args.lr_patience
    )
    
    # Mixed precision scaler
    scaler = GradScaler() if (args.use_amp and device.type == 'cuda') else None
    use_amp = args.use_amp and device.type == 'cuda'
    
    if use_amp:
        logger.info("Using mixed precision training (AMP)")
    
    start_epoch = 0
    best_val_loss = float('inf')
    early_stopping_counter = 0
    
    # Training history for visualization
    train_losses = []
    val_losses = []
    train_bbox_losses = []
    val_bbox_losses = []
    train_class_losses = []
    val_class_losses = []
    map_scores = []
    
    if args.resume:
        logger.info(f'Resuming from checkpoint: {args.resume}')
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        if 'scaler_state_dict' in checkpoint and scaler is not None:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint['best_val_loss']
        if 'train_losses' in checkpoint:
            train_losses = checkpoint.get('train_losses', [])
            val_losses = checkpoint.get('val_losses', [])
    
    logger.info('Starting training...')
    for epoch in range(start_epoch, args.epochs):
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch,
            scaler=scaler, use_amp=use_amp, max_grad_norm=args.max_grad_norm
        )
        
        val_metrics = validate(
            model, val_loader, criterion, device, epoch
        )
        
        # Update learning rate scheduler
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_metrics['loss'])
        current_lr = optimizer.param_groups[0]['lr']
        
        # Log LR reduction if it changed
        if current_lr < old_lr:
            logger.info(f'  Learning rate reduced: {old_lr:.6f} → {current_lr:.6f}')
        
        # Track history
        train_losses.append(train_metrics['loss'])
        val_losses.append(val_metrics['loss'])
        train_bbox_losses.append(train_metrics['bbox_loss'])
        val_bbox_losses.append(val_metrics['bbox_loss'])
        train_class_losses.append(train_metrics['class_loss'])
        val_class_losses.append(val_metrics['class_loss'])
        
        # Evaluate mAP if requested
        map_value = None
        if args.eval_map_every > 0 and epoch % args.eval_map_every == 0:
            logger.info('Computing mAP@0.5 on validation set...')
            try:
                from src.evaluate import evaluate_map
                map_value = evaluate_map(
                    model, val_loader, device, iou_threshold=0.5, score_threshold=0.5
                )
                map_scores.append(map_value)
                logger.info(f'  Val mAP@0.5: {map_value:.4f}')
            except Exception as e:
                logger.warning(f"Could not compute mAP: {e}")
                map_value = None
        
        logger.info(f'\nEpoch {epoch} Summary:')
        logger.info(f'  Train Loss: {train_metrics["loss"]:.4f} '
              f'(Bbox: {train_metrics["bbox_loss"]:.4f}, '
              f'Class: {train_metrics["class_loss"]:.4f})')
        logger.info(f'  Val Loss: {val_metrics["loss"]:.4f} '
              f'(Bbox: {val_metrics["bbox_loss"]:.4f}, '
              f'Class: {val_metrics["class_loss"]:.4f})')
        logger.info(f'  Learning Rate: {current_lr:.6f}')
        if map_value is not None:
            logger.info(f'  Val mAP@0.5: {map_value:.4f}')
        
        # Log to wandb
        if args.use_wandb and WANDB_AVAILABLE:
            log_dict = {
                "train/loss": train_metrics['loss'],
                "train/bbox_loss": train_metrics['bbox_loss'],
                "train/class_loss": train_metrics['class_loss'],
                "val/loss": val_metrics['loss'],
                "val/bbox_loss": val_metrics['bbox_loss'],
                "val/class_loss": val_metrics['class_loss'],
                "learning_rate": current_lr,
                "epoch": epoch
            }
            if map_value is not None:
                log_dict["val/map"] = map_value
            wandb.log(log_dict)
        
        is_best = val_metrics['loss'] < best_val_loss
        if is_best:
            best_val_loss = val_metrics['loss']
            early_stopping_counter = 0
            logger.info(f'  ✓ New best validation loss: {best_val_loss:.4f}')
        else:
            early_stopping_counter += 1
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_loss': train_metrics['loss'],
            'val_loss': val_metrics['loss'],
            'best_val_loss': best_val_loss,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'map_scores': map_scores if map_scores else None
        }
        if scaler is not None:
            checkpoint['scaler_state_dict'] = scaler.state_dict()
        
        # Save latest checkpoint
        torch.save(checkpoint, checkpoint_dir / 'latest_checkpoint.pth')
        
        # Save periodic checkpoints
        if epoch % 5 == 0:
            torch.save(checkpoint, checkpoint_dir / f'checkpoint_epoch_{epoch}.pth')
            cleanup_old_checkpoints(checkpoint_dir, max_checkpoints=args.max_checkpoints)
        
        if is_best:
            # Save best model
            torch.save(checkpoint, checkpoint_dir / 'best_model.pth')
            torch.save(model.state_dict(), checkpoint_dir / 'best_model_weights.pth')
            logger.info(f'  Saved best model to: {checkpoint_dir / "best_model.pth"}')
        
        # Save training curves
        if args.save_curves_every > 0 and epoch % args.save_curves_every == 0:
            save_training_curves(train_losses, val_losses, checkpoint_dir, epoch)
        
        # Early stopping
        if args.early_stopping_patience > 0:
            if early_stopping_counter >= args.early_stopping_patience:
                logger.info(f'Early stopping triggered after {epoch} epochs (patience: {args.early_stopping_patience})')
                break
        
        logger.info('-' * 60)
    
    # Final training curve
    save_training_curves(train_losses, val_losses, checkpoint_dir, epoch)
    
    logger.info('Training completed!')
    logger.info(f'Best validation loss: {best_val_loss:.4f}')
    logger.info(f'Best model saved to: {checkpoint_dir / "best_model.pth"}')
    
    if args.use_wandb and WANDB_AVAILABLE:
        wandb.finish()


if __name__ == '__main__':
    main()

