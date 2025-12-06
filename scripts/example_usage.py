"""
Example script showing how to use the text rewriter.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference import TextRewriter


def main():
    """Example usage of text rewriter."""
    
    # Path to trained model
    model_path = "models/checkpoints/best_model"
    
    # Check if model exists
    if not Path(model_path).exists():
        print(f"Error: Model not found at {model_path}")
        print("\nPlease train the model first:")
        print("  1. Prepare your dataset in data/raw/")
        print("  2. Run: python scripts/preprocess_data.py --input data/raw/your_dataset.csv")
        print("  3. Run: python scripts/train.py")
        return
    
    # Initialize rewriter
    print("Loading text rewriter model...")
    rewriter = TextRewriter(model_path)
    
    # Example 1: Single text rewriting
    print("\n" + "="*60)
    print("Example 1: Single Text Rewriting")
    print("="*60)
    
    toxic_text = "You're so stupid, can't you do anything right?"
    print(f"Input:  {toxic_text}")
    
    rewritten = rewriter.rewrite(toxic_text)
    print(f"Output: {rewritten}")
    
    # Example 2: Batch rewriting
    print("\n" + "="*60)
    print("Example 2: Batch Text Rewriting")
    print("="*60)
    
    texts = [
        "I don't care what you think, just do what I say!",
        "Why are you always making mistakes? You're useless.",
        "Stop wasting my time with your stupid questions."
    ]
    
    rewritten_texts = rewriter.rewrite(texts)
    
    for i, (original, rewritten) in enumerate(zip(texts, rewritten_texts), 1):
        print(f"\nText {i}:")
        print(f"  Input:  {original}")
        print(f"  Output: {rewritten}")
    
    # Example 3: Custom generation parameters
    print("\n" + "="*60)
    print("Example 3: Custom Generation Parameters")
    print("="*60)
    
    rewriter_custom = TextRewriter(
        model_path,
        num_beams=3,
        temperature=0.8,
        repetition_penalty=1.5
    )
    
    text = "Get out of here, nobody wants you around!"
    print(f"Input:  {text}")
    
    rewritten = rewriter_custom.rewrite(text)
    print(f"Output: {rewritten}")
    
    print("\n" + "="*60)
    print("Examples completed!")
    print("="*60)


if __name__ == "__main__":
    main()
