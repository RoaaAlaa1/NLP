"""
Prediction script for text rewriting.
"""

import sys
from pathlib import Path
import argparse

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import *
from src.inference import TextRewriter


def predict(
    checkpoint_path: str = None,
    text: str = None,
    interactive: bool = False
):
    """
    Run prediction with trained model.
    
    Args:
        checkpoint_path: Path to model checkpoint
        text: Text to rewrite (if not interactive)
        interactive: Run in interactive mode
    """
    # Default checkpoint path
    if checkpoint_path is None:
        checkpoint_path = CHECKPOINTS_DIR / "best_model"
    
    print("="*60)
    print("Text Rewriter - Prediction")
    print("="*60)
    print(f"\nLoading model from: {checkpoint_path}")
    
    # Initialize rewriter
    rewriter = TextRewriter(
        model_path=str(checkpoint_path),
        device=DEVICE,
        max_length=MAX_LENGTH,
        num_beams=NUM_BEAMS,
        temperature=TEMPERATURE,
        repetition_penalty=REPETITION_PENALTY,
        length_penalty=LENGTH_PENALTY,
        no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
        top_k=TOP_K,
        top_p=TOP_P
    )
    
    print("\nModel loaded successfully!")
    
    if interactive:
        # Interactive mode
        rewriter.rewrite_interactive()
    
    elif text:
        # Single prediction
        print("\n" + "="*60)
        print(f"Input:  {text}")
        result = rewriter.rewrite(text)
        print(f"Output: {result}")
        print("="*60)
    
    else:
        # Example predictions
        print("\n" + "="*60)
        print("Example Predictions:")
        print("="*60)
        
        examples = [
            "You're so stupid, can't you do anything right?",
            "I don't care what you think, just do what I say!",
            "Why are you always making mistakes? You're useless.",
        ]
        
        for i, example in enumerate(examples, 1):
            print(f"\nExample {i}:")
            print(f"  Input:  {example}")
            result = rewriter.rewrite(example)
            print(f"  Output: {result}")
        
        print("\n" + "="*60)
        print("\nTo rewrite your own text, use:")
        print('  python scripts/predict.py --text "Your text here"')
        print("\nFor interactive mode, use:")
        print('  python scripts/predict.py --interactive')
        print("="*60)


def main():
    parser = argparse.ArgumentParser(description="Predict with text rewriter model")
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--text',
        type=str,
        default=None,
        help='Text to rewrite'
    )
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Run in interactive mode'
    )
    
    args = parser.parse_args()
    
    predict(
        checkpoint_path=args.checkpoint,
        text=args.text,
        interactive=args.interactive
    )


if __name__ == "__main__":
    main()
