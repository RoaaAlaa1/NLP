# Text Rewriter Model (Toxic/Manipulative → Normal)

A sequence-to-sequence NLP model using mT5 that rewrites toxic or manipulative text into a normal, neutral tone.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Place your dataset in `data/raw/` directory

3. Preprocess and augment data:
```bash
python scripts/preprocess_data.py
```

4. Train the model:
```bash
python scripts/train.py
```

5. Run predictions:
```bash
python scripts/predict.py
```

## Usage

```python
from src.inference import TextRewriter

rewriter = TextRewriter("models/checkpoints/best_model.pt")
result = rewriter.rewrite("Your input text here")
print(result)
```
