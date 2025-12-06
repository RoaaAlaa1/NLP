# Text Rewriter Model Checkpoints

This directory stores model checkpoints during training.

## Checkpoint Structure

Each checkpoint includes:
- Model weights
- Tokenizer configuration
- Training state (optimizer, scheduler, epoch, etc.)

## Files

- `best_model/`: Best model based on validation loss
- `checkpoint_epoch_N/`: Periodic checkpoints saved every 5 epochs

## Usage

To load a checkpoint for inference:
```python
from src.inference import TextRewriter

rewriter = TextRewriter("models/checkpoints/best_model")
result = rewriter.rewrite("Your text here")
```

To resume training from a checkpoint, modify the training script to load the saved state.
