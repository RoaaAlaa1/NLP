"""
Helper script to add a 'rewritten' column to your dataset.
This creates basic rewritten versions - you should manually improve them for best results.
"""

import pandas as pd
import sys
from pathlib import Path

def create_basic_rewrites(text, label):
    """
    Create basic rewritten versions.
    Note: These are templates - manual review and improvement recommended!
    """
    label = label.lower()
    
    if label == 'toxic':
        # Basic toxic → normal conversions
        replacements = {
            'stupid': 'mistaken',
            'idiot': 'person',
            'dumb': 'unclear',
            'hate': 'disagree with',
            'terrible': 'concerning',
            'awful': 'suboptimal',
            'horrible': 'not ideal',
            'pathetic': 'ineffective',
            'useless': 'not helpful',
            'trash': 'low quality',
            'garbage': 'poor',
            'moron': 'person',
            'loser': 'person',
            'worst': 'concerning'
        }
        
        rewritten = text.lower()
        for toxic_word, normal_word in replacements.items():
            rewritten = rewritten.replace(toxic_word, normal_word)
        
        # Capitalize first letter
        rewritten = rewritten[0].upper() + rewritten[1:] if rewritten else rewritten
        
        # Add softening language
        if not any(phrase in rewritten.lower() for phrase in ['i think', 'perhaps', 'maybe', 'could']):
            rewritten = "I think " + rewritten.lower()
        
        return rewritten
    
    elif label == 'manipulative':
        # Basic manipulative → normal conversions
        if 'or else' in text.lower():
            return "Could you please help with this when you have time?"
        elif 'owe me' in text.lower():
            return "I would appreciate if you could return the favor."
        elif 'never speak' in text.lower() or 'never talk' in text.lower():
            return "This is important to me, and I hope you can help."
        elif 'everyone else' in text.lower():
            return "I'd like to hear your perspective on this."
        elif 'if you really cared' in text.lower() or 'if you loved' in text.lower():
            return "This would mean a lot to me if you could help."
        elif 'making me' in text.lower():
            return "I feel this is the best option."
        else:
            # Generic manipulative → normal
            return "I would appreciate your help with this. Let me know if you can."
    
    else:  # normal
        return ""  # No rewriting needed for normal text


def add_rewritten_column(input_file: str, output_file: str = None):
    """Add rewritten column to dataset."""
    
    input_path = Path(input_file)
    if not input_path.exists():
        print(f"Error: File not found: {input_file}")
        return
    
    # Set output file
    if output_file is None:
        output_file = input_path.parent / f"{input_path.stem}_with_rewrites{input_path.suffix}"
    
    print("="*60)
    print("Adding 'rewritten' column to dataset")
    print("="*60)
    print(f"\nInput:  {input_file}")
    print(f"Output: {output_file}")
    
    # Load dataset
    df = pd.read_csv(input_file)
    print(f"\nLoaded {len(df)} rows")
    print(f"Columns: {df.columns.tolist()}")
    
    # Check if label column exists
    if 'label' not in df.columns and 'Label' not in df.columns:
        print("\nError: No 'label' column found!")
        return
    
    # Normalize column names
    label_col = 'Label' if 'Label' in df.columns else 'label'
    text_col = 'Text' if 'Text' in df.columns else 'text'
    
    if text_col not in df.columns:
        print(f"\nError: No '{text_col}' column found!")
        return
    
    # Create rewritten column
    print("\nGenerating rewritten versions...")
    df['rewritten'] = df.apply(
        lambda row: create_basic_rewrites(row[text_col], row[label_col]),
        axis=1
    )
    
    # Normalize column names to lowercase
    df.columns = df.columns.str.lower()
    
    # Count rewrites
    num_rewrites = (df['rewritten'] != '').sum()
    print(f"Created {num_rewrites} rewritten versions")
    
    # Show samples
    print("\n" + "="*60)
    print("Sample Rewrites:")
    print("="*60)
    
    toxic_samples = df[df['label'].str.lower() == 'toxic'].head(3)
    manip_samples = df[df['label'].str.lower() == 'manipulative'].head(3)
    
    print("\nToxic examples:")
    for idx, row in toxic_samples.iterrows():
        print(f"\n  Original:  {row['text'][:100]}")
        print(f"  Rewritten: {row['rewritten'][:100]}")
    
    print("\nManipulative examples:")
    for idx, row in manip_samples.iterrows():
        print(f"\n  Original:  {row['text'][:100]}")
        print(f"  Rewritten: {row['rewritten'][:100]}")
    
    # Save
    df.to_csv(output_file, index=False)
    print("\n" + "="*60)
    print(f"✓ Saved to: {output_file}")
    print("="*60)
    
    print("\n" + "="*60)
    print("IMPORTANT: Manual Review Recommended!")
    print("="*60)
    print("\nThese are BASIC automated rewrites. For best model performance:")
    print("1. Open the CSV file")
    print("2. Review the 'rewritten' column")
    print("3. Improve the rewrites to be more natural and appropriate")
    print("4. Ensure they truly represent 'normal' tone")
    print("\nThen run:")
    print(f"  python scripts/preprocess_data.py --input {output_file}")
    print("="*60)


def main():
    # Find dataset in data/raw
    raw_dir = Path(__file__).parent.parent / "data" / "raw"
    
    # Look for CSV files
    csv_files = list(raw_dir.glob("*.csv"))
    csv_files = [f for f in csv_files if 'sample' not in f.name.lower() and 'with_rewrites' not in f.name.lower()]
    
    if not csv_files:
        print("No dataset found in data/raw/")
        print("Please place your dataset CSV there first.")
        return
    
    input_file = csv_files[0]
    add_rewritten_column(str(input_file))


if __name__ == "__main__":
    main()
