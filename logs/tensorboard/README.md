# Training Logs

This directory contains TensorBoard logs for training visualization.

## Viewing Logs

To view training progress in TensorBoard:

```bash
tensorboard --logdir=logs/tensorboard
```

Then open your browser to http://localhost:6006

## Metrics Logged

- Training loss
- Validation loss
- Validation perplexity
- BLEU score
- ROUGE scores
- Learning rate

## Notes

Logs are generated automatically during training.
