"""
Data preprocessing script.
Loads raw dataset, applies augmentation, and creates train/val/test splits.
"""

import sys
from pathlib import Path
import argparse
import random
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import *
from src.dataset import load_raw_dataset, prepare_rewrite_pairs, save_processed_data
from src.augmentation import augment_dataset


def preprocess_data(input_file: str, output_dir: str = None):
    """
    Preprocess and augment dataset.
    
    Args:
        input_file: Path to raw dataset file
        output_dir: Output directory for processed data
    """
    if output_dir is None:
        output_dir = PROCESSED_DATA_DIR
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("Data Preprocessing Pipeline")
    print("="*60)
    
    # Load raw dataset
    print(f"\n1. Loading raw dataset from {input_file}...")
    df = load_raw_dataset(input_file)
    print(f"   Loaded {len(df)} samples")
    print(f"   Classes: {df['label'].value_counts().to_dict()}")
    
    # Prepare rewrite pairs
    print(f"\n2. Preparing rewrite pairs...")
    pairs = prepare_rewrite_pairs(df, CLASSES_TO_REWRITE, NORMAL_CLASS)
    print(f"   Created {len(pairs)} rewrite pairs")
    
    if len(pairs) == 0:
        print("\nError: No rewrite pairs found!")
        print("Please ensure your dataset has:")
        print("  1. A 'rewritten' column with normal versions of toxic/manipulative text")
        print("  2. Or both toxic/manipulative and normal examples")
        return
    
    # Skip augmentation to save memory
    print(f"\n3. Skipping augmentation (using original {len(pairs)} samples)")
    
    # Convert to standard format
    processed_data = []
    for pair in pairs:
        processed_data.append({
            'input': pair['input'],
            'target': pair['target']
        })
    
    # Shuffle data
    random.seed(RANDOM_SEED)
    random.shuffle(processed_data)
    
    # Split data
    print(f"\n4. Splitting data...")
    total_size = len(processed_data)
    train_size = int(total_size * TRAIN_RATIO)
    val_size = int(total_size * VAL_RATIO)
    
    train_data = processed_data[:train_size]
    val_data = processed_data[train_size:train_size + val_size]
    test_data = processed_data[train_size + val_size:]
    
    print(f"   Train: {len(train_data)} samples")
    print(f"   Val: {len(val_data)} samples")
    print(f"   Test: {len(test_data)} samples")
    
    # Save processed data
    print(f"\n5. Saving processed data to {output_dir}...")
    save_processed_data(train_data, output_dir / "train.json")
    save_processed_data(val_data, output_dir / "val.json")
    save_processed_data(test_data, output_dir / "test.json")
    
    # Save statistics
    stats = {
        'total_samples': total_size,
        'train_samples': len(train_data),
        'val_samples': len(val_data),
        'test_samples': len(test_data),
        'original_samples': len(pairs),
        'augmentation_factor': 1.0,  # No augmentation
        'classes': df['label'].value_counts().to_dict()
    }
    
    with open(output_dir / "stats.json", 'w') as f:
        json.dump(stats, f, indent=2)
    
    print("\n" + "="*60)
    print("Preprocessing completed successfully!")
    print("="*60)
    
    # Show sample
    print("\nSample data:")
    for i, sample in enumerate(train_data[:3]):
        print(f"\nSample {i+1}:")
        print(f"  Input:  {sample['input'][:100]}...")
        print(f"  Target: {sample['target'][:100]}...")


def find_dataset_in_raw():
    """Find the first dataset file in data/raw directory."""
    raw_dir = Path(__file__).parent.parent / "data" / "raw"
    
    # Look for CSV or JSON files (excluding sample dataset and README)
    for pattern in ['*.csv', '*.json']:
        for file in raw_dir.glob(pattern):
            if file.name not in ['sample_dataset.csv', 'sample_dataset.json', 'README.md']:
                return str(file)
    
    # If no user dataset found, check for sample dataset
    for pattern in ['*.csv', '*.json']:
        for file in raw_dir.glob(pattern):
            if file.name in ['sample_dataset.csv', 'sample_dataset.json']:
                return str(file)
    
    return None


def main():
    parser = argparse.ArgumentParser(description="Preprocess dataset for text rewriting")
    parser.add_argument(
        '--input',
        type=str,
        default=None,
        help='Path to raw dataset file (CSV or JSON). If not provided, auto-detects from data/raw/'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output directory for processed data'
    )
    
    args = parser.parse_args()
    
    # Auto-detect dataset if not provided
    input_file = args.input
    if input_file is None:
        print("No input file specified. Searching data/raw/ directory...")
        input_file = find_dataset_in_raw()
        
        if input_file is None:
            print("\nError: No dataset found in data/raw/ directory!")
            print("\nPlease:")
            print("  1. Place your dataset (CSV or JSON) in data/raw/ directory")
            print("  2. Or specify the path: python scripts/preprocess_data.py --input path/to/your/dataset.csv")
            print("\nExpected format:")
            print("  - CSV/JSON with columns: 'text', 'label', 'rewritten'")
            print("  - label: normal/toxic/manipulative")
            print("  - rewritten: normal version (for toxic/manipulative)")
            return
        
        print(f"Found dataset: {input_file}\n")
    
    preprocess_data(input_file, args.output)


if __name__ == "__main__":
    main()
