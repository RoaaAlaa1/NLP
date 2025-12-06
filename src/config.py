"""
Configuration file for text rewriter model training.
"""

import torch
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
LOGS_DIR = PROJECT_ROOT / "logs"
TENSORBOARD_DIR = LOGS_DIR / "tensorboard"

# Create directories if they don't exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, CHECKPOINTS_DIR, TENSORBOARD_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Model Configuration
MODEL_NAME = "google/mt5-small"  # mT5-small (300M params) - better for small dataset
MAX_LENGTH = 128  # Reduced from 256 to save memory
MAX_TARGET_LENGTH = 128  # Reduced from 256 to save memory

# Training Configuration (Optimized for mt5-small)
BATCH_SIZE = 4  # Can increase with smaller model (300M params)
GRADIENT_ACCUMULATION_STEPS = 8  # Effective batch size = 4 * 8 = 32
LEARNING_RATE = 3e-4  # Increased from 1e-4 to speed up learning
WARMUP_RATIO = 0.1  # Warmup steps as ratio of total steps
WEIGHT_DECAY = 0.01  # Weight decay for AdamW
MAX_GRAD_NORM = 1.0  # Gradient clipping threshold
NUM_EPOCHS = 50  # Increased from 20 - model needs more training
LABEL_SMOOTHING = 0.1  # Label smoothing factor

# Regularization
DROPOUT_RATE = 0.2  # Dropout probability

# Early Stopping
EARLY_STOPPING_PATIENCE = 5  # Stop if no improvement for N epochs
MIN_DELTA = 0.01  # Minimum change to qualify as improvement

# Validation
EVAL_STEPS = 200  # Evaluate every N steps
SAVE_STEPS = 200  # Save checkpoint every N steps
LOGGING_STEPS = 50  # Log metrics every N steps
SAVE_TOTAL_LIMIT = 3  # Keep only best N checkpoints

# Data Augmentation
AUGMENTATION_FACTOR = 3  # Reduced: augment 900 to ~2700 (less memory)
USE_BACKTRANSLATION = False
USE_SYNONYM_REPLACEMENT = True
USE_RANDOM_DELETION = True
SYNONYM_REPLACEMENT_PROB = 0.2  # Probability of replacing a word
RANDOM_DELETION_PROB = 0.1  # Probability of deleting a word

# Data Split Ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Generation Configuration (for inference)
NUM_BEAMS = 5  # Beam search width
TEMPERATURE = 0.7  # Sampling temperature
REPETITION_PENALTY = 1.2  # Penalty for repetition
LENGTH_PENALTY = 1.0  # Length penalty for beam search
NO_REPEAT_NGRAM_SIZE = 3  # Prevent repeating n-grams
TOP_K = 50  # Top-k sampling
TOP_P = 0.95  # Nucleus sampling

# Mixed Precision Training
USE_FP16 = torch.cuda.is_available()  # Use FP16 if GPU available

# Device Configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 0  # Set to 0 to avoid memory issues on Windows

# Seed for reproducibility
RANDOM_SEED = 42

# Logging
VERBOSE = True  # Print detailed logs
SAVE_GENERATIONS = True  # Save sample generations during validation

# Target Metrics
TARGET_VAL_LOSS = 4.0  # Target validation loss

# Input/Output Format
INPUT_PREFIX = "rewrite: "  # Prefix for input text
CLASSES_TO_REWRITE = ["toxic", "manipulative"]  # Classes that need rewriting
NORMAL_CLASS = "normal"  # Target class
