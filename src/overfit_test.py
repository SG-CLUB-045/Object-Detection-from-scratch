"""
Overfitting test: Train on 10 images to verify the pipeline works.
If mAP doesn't reach >0.8 on these 10 images, there's a bug.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from tqdm import tqdm

from src.model import create_model
from src.dataset import load_voc_dataset, split_dataset, VOCDataset, collate_fn
from src.augmentation import get_train_augmentation, get_val_augmentation, apply_augmentation
from src.train import DetectionLoss
from torch.utils.data import DataLoader, Subset
from src.utils import calculate_iou, denormalize_boxes
from torchmetrics.detection import MeanAveragePrecision

def overfit_test():
    """Test if model can overfit on 10 images."""
    print("="*60)
    print("OVERFITTING TEST - Training on 10 images")
    print("="*60)
    print("Expected: mAP > 0.8 after training")
    print("If not achieved, there's a bug in the pipeline.")
    print("="*60 + "\n")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}\n')
    
    # Load dataset
    voc_dir = Path("data/voc2007")
    dataset = load_voc_dataset(voc_dir)
    
    # Take only first 10 images
    small_dataset = dataset[:10]
    print(f"Using {len(small_dataset)} images for overfitting test\n")
    
    # Create dataset with augmentation
    def train_transform(img, boxes, labels, orig_size):
        aug = get_train_augmentation(224)
        return apply_augmentation(img, boxes, labels, aug, orig_size)
    
    train_dataset = VOCDataset(small_dataset, transform=train_transform, input_size=224)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
    
    # Create model
    model = create_model(num_classes=3, input_size=224)
    model = model.to(device)
    
    # Loss and optimizer
    criterion = DetectionLoss(bbox_weight=1.0, class_weight=1.0)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    # Train for 50 epochs
    print("Training for 50 epochs...\n")
    for epoch in range(50):
        model.train()
        total_loss = 0.0
        
        for batch in train_loader:
            images = batch['images'].to(device)
            boxes = batch['boxes']
            labels = batch['labels']
            
            optimizer.zero_grad()
            pred_bboxes, pred_classes = model(images)
            
            loss, bbox_loss, class_loss = criterion(pred_bboxes, pred_classes, boxes, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/50: Loss = {avg_loss:.4f}")
    
    # Evaluate on same 10 images
    print("\n" + "="*60)
    print("EVALUATING ON TRAINING IMAGES")
    print("="*60)
    
    def val_transform(img, boxes, labels, orig_size):
        aug = get_val_augmentation(224)
        return apply_augmentation(img, boxes, labels, aug, orig_size)
    
    val_dataset = VOCDataset(small_dataset, transform=val_transform, input_size=224)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)
    
    model.eval()
    map_metric = MeanAveragePrecision(box_format='cxcywh', iou_type='bbox', iou_thresholds=[0.5])
    
    with torch.no_grad():
        for batch in val_loader:
            images = batch['images'].to(device)
            target_boxes = batch['boxes']
            target_labels = batch['labels']
            original_sizes = batch['original_sizes']
            
            pred_bboxes, pred_classes = model(images)
            
            batch_size = images.size(0)
            for b in range(batch_size):
                pred_boxes_b = pred_bboxes[b].cpu()
                pred_scores_b = torch.softmax(pred_classes[b], dim=1).cpu()
                
                max_scores, class_indices = torch.max(pred_scores_b[:, :3], dim=1)
                valid_mask = max_scores >= 0.3
                
                if valid_mask.sum() == 0:
                    pred_dict = {
                        'boxes': torch.zeros((0, 4), dtype=torch.float),
                        'scores': torch.zeros((0,), dtype=torch.float),
                        'labels': torch.zeros((0,), dtype=torch.long)
                    }
                else:
                    pred_boxes_filtered = pred_boxes_b[valid_mask]
                    pred_scores_filtered = max_scores[valid_mask]
                    pred_labels_filtered = class_indices[valid_mask]
                    
                    img_width, img_height = original_sizes[b]
                    pred_boxes_pixel = denormalize_boxes(pred_boxes_filtered, img_width, img_height)
                    
                    pred_dict = {
                        'boxes': pred_boxes_pixel,
                        'scores': pred_scores_filtered,
                        'labels': pred_labels_filtered
                    }
                
                target_boxes_b = target_boxes[b].cpu()
                target_labels_b = target_labels[b].cpu()
                
                if len(target_boxes_b) > 0:
                    img_width, img_height = original_sizes[b]
                    target_boxes_pixel = denormalize_boxes(target_boxes_b, img_width, img_height)
                    
                    target_dict = {
                        'boxes': target_boxes_pixel,
                        'labels': target_labels_b
                    }
                else:
                    target_dict = {
                        'boxes': torch.zeros((0, 4), dtype=torch.float),
                        'labels': torch.zeros((0,), dtype=torch.long)
                    }
                
                map_metric.update([pred_dict], [target_dict])
    
    map_result = map_metric.compute()
    map_value = map_result['map'].item()
    
    print(f"\nResult: mAP@0.5 = {map_value:.4f}")
    print("\n" + "="*60)
    if map_value > 0.8:
        print("✓ SUCCESS: Model can overfit! Pipeline is working.")
        print("  You can proceed with full training.")
    else:
        print("✗ FAILURE: Model cannot overfit. There's a bug in the pipeline.")
        print("  Check:")
        print("    - Bounding box format consistency")
        print("    - Loss calculation")
        print("    - Model architecture")
    print("="*60)

if __name__ == '__main__':
    overfit_test()
