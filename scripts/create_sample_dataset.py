"""
Helper script to create a sample dataset for testing.
This creates a small example dataset to test the pipeline.
"""

import pandas as pd
import json
from pathlib import Path

# Sample data
sample_data = [
    # Toxic examples with rewrites
    {"text": "You're so stupid!", "label": "toxic", "rewritten": "I think there might be a misunderstanding."},
    {"text": "This is the dumbest thing I've ever seen.", "label": "toxic", "rewritten": "I have some concerns about this approach."},
    {"text": "You're completely useless.", "label": "toxic", "rewritten": "I think we need to work on improving this."},
    {"text": "What an idiot!", "label": "toxic", "rewritten": "I disagree with that decision."},
    {"text": "You're a terrible person.", "label": "toxic", "rewritten": "I think we have different perspectives."},
    {"text": "Shut up, nobody cares.", "label": "toxic", "rewritten": "Let's focus on the main topic."},
    {"text": "You're pathetic and weak.", "label": "toxic", "rewritten": "I think you could approach this differently."},
    {"text": "Get lost, loser.", "label": "toxic", "rewritten": "I'd prefer to discuss this another time."},
    {"text": "You're trash at this.", "label": "toxic", "rewritten": "This could use some improvement."},
    {"text": "You make me sick.", "label": "toxic", "rewritten": "I'm feeling uncomfortable with this situation."},
    
    # Manipulative examples with rewrites
    {"text": "If you don't do this, I'll never speak to you again.", "label": "manipulative", "rewritten": "I would really appreciate if you could help with this."},
    {"text": "You owe me after everything I've done for you.", "label": "manipulative", "rewritten": "I'd be grateful if you could return the favor."},
    {"text": "Do it now or else!", "label": "manipulative", "rewritten": "Could you please prioritize this task?"},
    {"text": "Everyone else agrees with me, you're the only one who doesn't.", "label": "manipulative", "rewritten": "I'd like to hear your perspective on this."},
    {"text": "If you really cared about me, you would do this.", "label": "manipulative", "rewritten": "This would mean a lot to me if you could help."},
    {"text": "You're making me do this.", "label": "manipulative", "rewritten": "I feel that this is the best option for us."},
    {"text": "Fine, forget I asked. I'll just do everything myself.", "label": "manipulative", "rewritten": "I understand if you're busy. Let me know if you can help."},
    {"text": "You always do this to me.", "label": "manipulative", "rewritten": "I've noticed this pattern and I'd like to discuss it."},
    {"text": "I guess I'm just not important to you.", "label": "manipulative", "rewritten": "I'd like to spend more time together if possible."},
    {"text": "After all I've sacrificed for you?", "label": "manipulative", "rewritten": "I've been happy to support you and hope we can support each other."},
    
    # Normal examples (no rewriting needed)
    {"text": "Thank you for your help.", "label": "normal", "rewritten": ""},
    {"text": "I appreciate your time.", "label": "normal", "rewritten": ""},
    {"text": "Could you please help me with this?", "label": "normal", "rewritten": ""},
    {"text": "I understand your perspective.", "label": "normal", "rewritten": ""},
    {"text": "Let's work together on this.", "label": "normal", "rewritten": ""},
    {"text": "I'd like to discuss this further.", "label": "normal", "rewritten": ""},
    {"text": "That's a great idea!", "label": "normal", "rewritten": ""},
    {"text": "I'm happy to help.", "label": "normal", "rewritten": ""},
    {"text": "Let me know if you need anything.", "label": "normal", "rewritten": ""},
    {"text": "I respect your decision.", "label": "normal", "rewritten": ""},
]

def create_sample_dataset():
    """Create a sample dataset for testing."""
    
    # Create output directory
    output_dir = Path(__file__).parent.parent / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save as CSV
    df = pd.DataFrame(sample_data)
    csv_path = output_dir / "sample_dataset.csv"
    df.to_csv(csv_path, index=False)
    print(f"Created sample CSV dataset: {csv_path}")
    print(f"  Total samples: {len(df)}")
    print(f"  Classes: {df['label'].value_counts().to_dict()}")
    
    # Save as JSON
    json_path = output_dir / "sample_dataset.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(sample_data, f, indent=2, ensure_ascii=False)
    print(f"\nCreated sample JSON dataset: {json_path}")
    
    print("\n" + "="*60)
    print("Sample dataset created successfully!")
    print("="*60)
    print("\nNext steps:")
    print("1. Review the dataset: data/raw/sample_dataset.csv")
    print("2. Preprocess: python scripts/preprocess_data.py --input data/raw/sample_dataset.csv")
    print("3. Train: python scripts/train.py")
    print("="*60)
    
    return csv_path, json_path


if __name__ == "__main__":
    create_sample_dataset()
