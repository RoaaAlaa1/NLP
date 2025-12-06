"""
Utility script to evaluate model on test set.
"""

import sys
from pathlib import Path
import argparse
import torch
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import *
from src.model import TextRewriterModel
from src.dataset import load_processed_data
from src.evaluator import RewriteEvaluator, compute_perplexity
from src.inference import TextRewriter


def evaluate_model(checkpoint_path: str = None, test_data_path: str = None):
    """
    Evaluate model on test set.
    
    Args:
        checkpoint_path: Path to model checkpoint
        test_data_path: Path to test data
    """
    # Default paths
    if checkpoint_path is None:
        checkpoint_path = CHECKPOINTS_DIR / "best_model"
    if test_data_path is None:
        test_data_path = PROCESSED_DATA_DIR / "test.json"
    
    print("="*60)
    print("Model Evaluation")
    print("="*60)
    
    # Load test data
    print(f"\nLoading test data from {test_data_path}...")
    test_data = load_processed_data(test_data_path)
    print(f"Test samples: {len(test_data)}")
    
    # Load model
    print(f"\nLoading model from {checkpoint_path}...")
    rewriter = TextRewriter(
        model_path=str(checkpoint_path),
        device=DEVICE
    )
    
    # Generate predictions
    print("\nGenerating predictions...")
    predictions = []
    references = []
    
    for sample in tqdm(test_data):
        input_text = sample['input']
        target_text = sample['target']
        
        pred_text = rewriter.rewrite(input_text)
        
        predictions.append(pred_text)
        references.append(target_text)
    
    # Compute metrics
    print("\nComputing metrics...")
    evaluator = RewriteEvaluator()
    metrics = evaluator.compute_all_metrics(predictions, references)
    
    # Print results
    print("\n" + "="*60)
    print("Evaluation Results:")
    print("="*60)
    for metric, value in metrics.items():
        print(f"  {metric.upper()}: {value:.4f}")
    print("="*60)
    
    # Show sample predictions
    print("\nSample Predictions:")
    print("="*60)
    for i in range(min(5, len(predictions))):
        print(f"\nSample {i+1}:")
        print(f"  Input:  {test_data[i]['input']}")
        print(f"  Target: {references[i]}")
        print(f"  Pred:   {predictions[i]}")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description="Evaluate text rewriter model")
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--test-data',
        type=str,
        default=None,
        help='Path to test data'
    )
    
    args = parser.parse_args()
    
    evaluate_model(
        checkpoint_path=args.checkpoint,
        test_data_path=args.test_data
    )


if __name__ == "__main__":
    main()
