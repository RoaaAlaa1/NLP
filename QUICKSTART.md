# Quick Start Guide

## 1. Installation

```bash
cd W:\text-rewriter-model
pip install -r requirements.txt
```

## 2. Prepare Your Dataset

Place your dataset in `data/raw/` directory. Required format:

**CSV or JSON with columns:**
- `text`: Original text
- `label`: Class (normal/toxic/manipulative)
- `rewritten`: Rewritten version (for toxic/manipulative only)

Example CSV:
```csv
text,label,rewritten
"You're so stupid!",toxic,"I think there's a misunderstanding."
"Do what I say!",manipulative,"Could you please help with this?"
"Thank you!",normal,
```

## 3. Preprocess Data

```bash
python scripts/preprocess_data.py
```

The script will automatically find your dataset in `data/raw/` directory.

Or specify manually:
```bash
python scripts/preprocess_data.py --input data/raw/your_dataset.csv
```

This will:
- Load and validate your dataset
- Apply data augmentation (1000 → ~6000 samples)
- Create train/val/test splits (70/15/15)
- Save processed data to `data/processed/`

## 4. Train Model

```bash
python scripts/train.py
```

Training will:
- Use mT5-base model (580M parameters)
- Train for up to 20 epochs with early stopping
- Target validation loss ≤ 4.0
- Save best model to `models/checkpoints/best_model/`
- Log metrics to TensorBoard

**Monitor training:**
```bash
tensorboard --logdir=logs/tensorboard
```

## 5. Run Predictions

**Interactive mode:**
```bash
python scripts/predict.py --interactive
```

**Single prediction:**
```bash
python scripts/predict.py --text "Your text here"
```

**Example predictions:**
```bash
python scripts/predict.py
```

## 6. Evaluate Model

```bash
python scripts/evaluate.py
```

This computes BLEU, ROUGE, and other metrics on the test set.

## Expected Training Time

- ~2-6 hours on a 14GB GPU for 6000 samples
- Depends on GPU type and batch size

## Tips for Best Results

1. **Dataset Quality**: Ensure your 'rewritten' versions are high quality
2. **Augmentation**: With only 1000 samples, augmentation is crucial
3. **Validation Loss**: Target ≤ 4.0 is achievable with proper data
4. **Patience**: Let early stopping work - don't stop training too early
5. **GPU Memory**: If OOM errors occur, reduce BATCH_SIZE in `src/config.py`

## Troubleshooting

**Out of Memory:**
- Reduce `BATCH_SIZE` in `src/config.py` (try 2 or 1)
- Reduce `MAX_LENGTH` to 128

**Poor Performance:**
- Check data quality
- Increase augmentation factor
- Train longer (increase `NUM_EPOCHS`)
- Try lower learning rate (5e-5)

**Validation loss not improving:**
- Check if dataset has good quality rewritten versions
- Ensure sufficient data diversity
- Try different hyperparameters
