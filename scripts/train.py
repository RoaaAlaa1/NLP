"""
Main training script for text rewriter model.
"""

import sys
from pathlib import Path
import argparse
import torch
import os
import warnings
import gc

# Suppress transformers warnings about generation flags
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
warnings.filterwarnings('ignore', category=UserWarning)

# Clear GPU memory before starting
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    gc.collect()
    print("GPU memory cleared before training")

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import *
from src.model import TextRewriterModel
from src.dataset import load_processed_data, create_dataloaders
from src.trainer import Trainer


def train_model(
    train_data_path: str = None,
    val_data_path: str = None,
    resume_from: str = None
):
    """
    Train the text rewriter model.
    
    Args:
        train_data_path: Path to training data
        val_data_path: Path to validation data
        resume_from: Path to checkpoint to resume from
    """
    # Set default paths
    if train_data_path is None:
        train_data_path = PROCESSED_DATA_DIR / "train.json"
    if val_data_path is None:
        val_data_path = PROCESSED_DATA_DIR / "val.json"
    
    print("="*60)
    print("Text Rewriter Model - Training")
    print("="*60)
    
    # Load data
    print(f"\n1. Loading data...")
    print(f"   Train: {train_data_path}")
    print(f"   Val: {val_data_path}")
    
    train_data = load_processed_data(train_data_path)
    val_data = load_processed_data(val_data_path)
    
    print(f"   Train samples: {len(train_data)}")
    print(f"   Val samples: {len(val_data)}")
    
    # Initialize model
    print(f"\n2. Initializing model...")
    print(f"   Model: {MODEL_NAME}")
    print(f"   Device: {DEVICE}")
    
    model = TextRewriterModel(
        model_name=MODEL_NAME,
        dropout_rate=DROPOUT_RATE
    )
    
    print(f"   Total parameters: {model.get_num_parameters():,}")
    print(f"   Trainable parameters: {model.get_num_trainable_parameters():,}")
    
    # Create dataloaders
    print(f"\n3. Creating dataloaders...")
    train_loader, val_loader, _ = create_dataloaders(
        train_data=train_data,
        val_data=val_data,
        test_data=[],  # Not needed for training
        tokenizer=model.tokenizer,
        batch_size=BATCH_SIZE,
        max_length=MAX_LENGTH,
        input_prefix=INPUT_PREFIX,
        num_workers=NUM_WORKERS
    )
    
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")
    print(f"   Batch size: {BATCH_SIZE}")
    print(f"   Gradient accumulation steps: {GRADIENT_ACCUMULATION_STEPS}")
    print(f"   Effective batch size: {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
    
    # Initialize trainer
    print(f"\n4. Initializing trainer...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        max_grad_norm=MAX_GRAD_NORM,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        device=DEVICE,
        checkpoint_dir=str(CHECKPOINTS_DIR),
        log_dir=str(TENSORBOARD_DIR),
        label_smoothing=LABEL_SMOOTHING,
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        min_delta=MIN_DELTA
    )
    
    print(f"   Learning rate: {LEARNING_RATE}")
    print(f"   Warmup ratio: {WARMUP_RATIO}")
    print(f"   Weight decay: {WEIGHT_DECAY}")
    print(f"   Max grad norm: {MAX_GRAD_NORM}")
    print(f"   Label smoothing: {LABEL_SMOOTHING}")
    print(f"   Early stopping patience: {EARLY_STOPPING_PATIENCE}")
    
    # Training configuration
    print(f"\n5. Training configuration:")
    print(f"   Epochs: {NUM_EPOCHS}")
    print(f"   Eval steps: {EVAL_STEPS}")
    print(f"   Save steps: {SAVE_STEPS}")
    print(f"   Logging steps: {LOGGING_STEPS}")
    print(f"   Target val loss: {TARGET_VAL_LOSS}")
    
    # Start training
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60 + "\n")
    
    try:
        trainer.train(
            num_epochs=NUM_EPOCHS,
            eval_steps=EVAL_STEPS,
            save_steps=SAVE_STEPS,
            logging_steps=LOGGING_STEPS
        )
        
        print("\n" + "="*60)
        print("Training completed successfully!")
        print(f"Best validation loss: {trainer.best_val_loss:.4f}")
        print(f"Best model saved at: {CHECKPOINTS_DIR / 'best_model'}")
        print("="*60)
        
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
        print(f"Current best validation loss: {trainer.best_val_loss:.4f}")
        print(f"Checkpoints saved at: {CHECKPOINTS_DIR}")
    
    except Exception as e:
        print(f"\n\nError during training: {e}")
        import traceback
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description="Train text rewriter model")
    parser.add_argument(
        '--train-data',
        type=str,
        default=None,
        help='Path to training data'
    )
    parser.add_argument(
        '--val-data',
        type=str,
        default=None,
        help='Path to validation data'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    
    args = parser.parse_args()
    
    train_model(
        train_data_path=args.train_data,
        val_data_path=args.val_data,
        resume_from=args.resume
    )


if __name__ == "__main__":
    main()
