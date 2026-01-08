"""
Script to extract and save only model weights from checkpoint (reduces file size).
"""
import torch
from pathlib import Path
import argparse
from src.model import create_model

def main():
    parser = argparse.ArgumentParser(description='Extract model weights from checkpoint')
    parser.add_argument('--checkpoint_path', type=str, required=True,
                        help='Path to checkpoint file')
    parser.add_argument('--output_path', type=str, default=None,
                        help='Output path for weights (default: same as checkpoint with _weights.pth)')
    parser.add_argument('--input_size', type=int, default=224,
                        help='Input image size')
    
    args = parser.parse_args()
    
    checkpoint_path = Path(args.checkpoint_path)
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found: {checkpoint_path}")
        return
    
    # Determine output path
    if args.output_path:
        output_path = Path(args.output_path)
    else:
        output_path = checkpoint_path.parent / f"{checkpoint_path.stem}_weights.pth"
    
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Get model state dict
    if 'model_state_dict' in checkpoint:
        model_state_dict = checkpoint['model_state_dict']
        print("Found 'model_state_dict' in checkpoint")
    else:
        # Assume entire checkpoint is the state dict
        model_state_dict = checkpoint
        print("Using checkpoint as state dict")
    
    # Create model to verify state dict
    model = create_model(num_classes=3, input_size=args.input_size)
    try:
        model.load_state_dict(model_state_dict)
        print("✓ State dict is valid")
    except Exception as e:
        print(f"Error loading state dict: {e}")
        return
    
    # Save only weights
    torch.save(model_state_dict, output_path)
    
    # Check file sizes
    checkpoint_size = checkpoint_path.stat().st_size / (1024 * 1024)
    weights_size = output_path.stat().st_size / (1024 * 1024)
    
    print(f"\nFile sizes:")
    print(f"  Checkpoint: {checkpoint_size:.2f} MB")
    print(f"  Weights only: {weights_size:.2f} MB")
    print(f"  Reduction: {checkpoint_size - weights_size:.2f} MB ({(1 - weights_size/checkpoint_size)*100:.1f}%)")
    print(f"\nSaved model weights to: {output_path}")

if __name__ == '__main__':
    main()
