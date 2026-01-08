"""
Debug script to validate bounding box format and check IoU calculations.
"""
import torch
from pathlib import Path
from src.model import create_model
from src.dataset import create_dataloaders
from src.utils import calculate_iou, denormalize_boxes
import numpy as np

def debug_bbox_format():
    """Debug bounding box format consistency."""
    print("="*60)
    print("BOUNDING BOX FORMAT DEBUG")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load a small subset
    voc_dir = Path("data/voc2007")
    train_loader, _, _ = create_dataloaders(
        voc_dir=voc_dir,
        batch_size=4,
        input_size=224,
        num_workers=0
    )
    
    # Get one batch
    batch = next(iter(train_loader))
    images = batch['images']
    boxes = batch['boxes']
    labels = batch['labels']
    original_sizes = batch['original_sizes']
    
    print(f"\nBatch size: {len(images)}")
    print(f"Image shape: {images[0].shape}")
    
    # Check box formats
    for i in range(len(boxes)):
        if len(boxes[i]) > 0:
            print(f"\n--- Image {i} ---")
            print(f"Original size: {original_sizes[i]}")
            print(f"Number of objects: {len(boxes[i])}")
            
            # Check normalized boxes
            norm_boxes = boxes[i]
            print(f"\nNormalized boxes (x, y, w, h):")
            for j, box in enumerate(norm_boxes):
                x, y, w, h = box.numpy()
                print(f"  Box {j}: x={x:.3f}, y={y:.3f}, w={w:.3f}, h={h:.3f}")
                print(f"    -> Should be in range [0, 1]: x in [0,1]={0<=x<=1}, y in [0,1]={0<=y<=1}")
            
            # Denormalize
            img_w, img_h = original_sizes[i]
            pixel_boxes = denormalize_boxes(norm_boxes, img_w, img_h)
            print(f"\nPixel boxes (x, y, w, h):")
            for j, box in enumerate(pixel_boxes):
                x, y, w, h = box.numpy()
                x1, y1 = x - w/2, y - h/2
                x2, y2 = x + w/2, y + h/2
                print(f"  Box {j}: center=({x:.1f}, {y:.1f}), size=({w:.1f}, {h:.1f})")
                print(f"    -> Corners: ({x1:.1f}, {y1:.1f}) to ({x2:.1f}, {y2:.1f})")
                print(f"    -> Within image bounds: x1>=0={x1>=0}, y1>=0={y1>=0}, x2<={img_w}={x2<=img_w}, y2<={img_h}={y2<=img_h}")
    
    # Test IoU calculation
    print("\n" + "="*60)
    print("IoU CALCULATION TEST")
    print("="*60)
    
    if len(boxes[0]) >= 2:
        box1 = boxes[0][0:1]  # First box
        box2 = boxes[0][1:2]  # Second box
        iou = calculate_iou(box1, box2)
        print(f"\nIoU between first two boxes: {iou.item():.4f}")
        print(f"Expected range: [0, 1]")
    
    print("\n" + "="*60)
    print("DEBUG COMPLETE")
    print("="*60)

if __name__ == '__main__':
    debug_bbox_format()
