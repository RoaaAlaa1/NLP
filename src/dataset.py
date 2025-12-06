"""
Dataset class for loading and processing text rewriting data.
"""

import torch
from torch.utils.data import Dataset
from transformers import MT5Tokenizer
from typing import List, Dict, Optional
import pandas as pd
import json
from pathlib import Path


class TextRewriteDataset(Dataset):
    """Dataset for text rewriting task."""
    
    def __init__(
        self,
        data: List[Dict[str, str]],
        tokenizer: MT5Tokenizer,
        max_length: int = 256,
        input_prefix: str = "rewrite: "
    ):
        """
        Initialize dataset.
        
        Args:
            data: List of dicts with 'input' and 'target' keys
            tokenizer: MT5 tokenizer
            max_length: Maximum sequence length
            input_prefix: Prefix to add to input text
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.input_prefix = input_prefix
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single item from the dataset."""
        item = self.data[idx]
        
        # Add prefix to input
        input_text = self.input_prefix + item['input']
        target_text = item['target']
        
        # Tokenize input
        input_encoding = self.tokenizer(
            input_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Tokenize target
        target_encoding = self.tokenizer(
            target_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Get input_ids and attention_mask
        input_ids = input_encoding['input_ids'].squeeze()
        attention_mask = input_encoding['attention_mask'].squeeze()
        
        # Get target ids (labels)
        labels = target_encoding['input_ids'].squeeze()
        
        # Replace padding token id with -100 so they're ignored in loss
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }


def load_raw_dataset(file_path: str) -> pd.DataFrame:
    """
    Load raw dataset from CSV or JSON file.
    
    Expected format:
    - CSV: columns 'text', 'label', optionally 'rewritten'
    - JSON: list of objects with 'text', 'label', optionally 'rewritten'
    
    Args:
        file_path: Path to dataset file
        
    Returns:
        DataFrame with dataset
    """
    file_path = Path(file_path)
    
    if file_path.suffix == '.csv':
        df = pd.read_csv(file_path)
    elif file_path.suffix == '.json':
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        df = pd.DataFrame(data)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    # Validate required columns
    if 'text' not in df.columns or 'label' not in df.columns:
        raise ValueError("Dataset must have 'text' and 'label' columns")
    
    return df


def prepare_rewrite_pairs(
    df: pd.DataFrame,
    classes_to_rewrite: List[str] = ['toxic', 'manipulative'],
    normal_class: str = 'normal'
) -> List[Dict[str, str]]:
    """
    Prepare input-target pairs for rewriting using semantic similarity pairing.
    
    Strategy:
    1. If 'rewritten' column exists, use it
    2. Otherwise, use semantic similarity to pair toxic/manipulative with similar normal texts
    3. Also add identity pairs (normal → normal) to teach the model to preserve normal text
    
    Args:
        df: DataFrame with dataset
        classes_to_rewrite: List of classes that need rewriting
        normal_class: Target class label
        
    Returns:
        List of dicts with 'input' and 'target' keys
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    
    pairs = []
    
    # Normalize column names (handle case variations)
    df.columns = df.columns.str.lower()
    
    # Normalize label values (handle case variations like 'Toxic' vs 'toxic')
    if 'label' in df.columns:
        df['label'] = df['label'].str.lower()
    
    # Update classes to lowercase
    classes_to_rewrite = [c.lower() for c in classes_to_rewrite]
    normal_class = normal_class.lower()
    
    # Filter for classes that need rewriting
    df_to_rewrite = df[df['label'].isin(classes_to_rewrite)].copy()
    
    # Get normal examples
    df_normal = df[df['label'] == normal_class].copy()
    
    if 'rewritten' in df.columns:
        # Use provided rewritten versions
        print("Using 'rewritten' column for target texts...")
        for _, row in df_to_rewrite.iterrows():
            if pd.notna(row['rewritten']) and row['rewritten'].strip():
                pairs.append({
                    'input': row['text'],
                    'target': row['rewritten'],
                    'original_label': row['label']
                })
    else:
        # No rewritten column - use semantic similarity pairing
        print(f"\nNo 'rewritten' column found. Using semantic similarity pairing...")
        print(f"Toxic/Manipulative texts: {len(df_to_rewrite)}")
        print(f"Normal texts: {len(df_normal)}")
        
        if len(df_normal) == 0:
            print("\n" + "="*60)
            print("ERROR: No normal examples found in dataset!")
            print("="*60)
            print("\nYour dataset needs normal examples to learn from.")
            print(f"Found classes: {df['label'].unique().tolist()}")
            print("\nPlease ensure your dataset has rows with label='normal'")
            print("="*60)
            return []
        
        # Get texts
        toxic_texts = df_to_rewrite['text'].tolist()
        normal_texts = df_normal['text'].tolist()
        
        print("\nComputing semantic similarities...")
        
        # Use TF-IDF to find semantically similar normal texts
        vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        
        try:
            # Fit on all texts
            all_texts = toxic_texts + normal_texts
            vectorizer.fit(all_texts)
            
            # Transform
            toxic_vectors = vectorizer.transform(toxic_texts)
            normal_vectors = vectorizer.transform(normal_texts)
            
            # Compute similarity matrix
            similarity_matrix = cosine_similarity(toxic_vectors, normal_vectors)
            
            # For each toxic/manipulative text, find the most similar normal text
            for i, (idx, row) in enumerate(df_to_rewrite.iterrows()):
                # Get most similar normal text
                most_similar_idx = np.argmax(similarity_matrix[i])
                target_text = normal_texts[most_similar_idx]
                
                pairs.append({
                    'input': row['text'],
                    'target': target_text,
                    'original_label': row['label']
                })
            
            print(f"Created {len(pairs)} semantically-paired samples")
            
        except Exception as e:
            print(f"Warning: Semantic pairing failed ({e}), using diverse sampling instead...")
            
            # Fallback: distribute normal examples evenly
            import random
            random.seed(42)
            
            for idx, row in df_to_rewrite.iterrows():
                # Pick a random normal text
                target_text = random.choice(normal_texts)
                
                pairs.append({
                    'input': row['text'],
                    'target': target_text,
                    'original_label': row['label']
                })
        
        # Add identity pairs: normal → normal (to teach preservation)
        print(f"\nAdding {len(df_normal)} identity pairs (normal → normal)")
        for _, row in df_normal.iterrows():
            pairs.append({
                'input': row['text'],
                'target': row['text'],  # Same text for normal
                'original_label': row['label']
            })
        
        print(f"\nTotal training pairs: {len(pairs)}")
        print("  - Toxic/Manipulative → Normal (similar): {0}".format(len(df_to_rewrite)))
        print("  - Normal → Normal (identity): {0}".format(len(df_normal)))
        
        print("\nTraining strategy:")
        print("  1. Model learns to transform toxic/manipulative to similar normal text")
        print("  2. Model learns to preserve already-normal text (identity)")
        print("  3. Result: Rewrites problematic text while keeping normal text unchanged")
    
    return pairs


def save_processed_data(data: List[Dict[str, str]], output_path: str):
    """Save processed data to JSON file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_processed_data(input_path: str) -> List[Dict[str, str]]:
    """Load processed data from JSON file."""
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def create_dataloaders(
    train_data: List[Dict[str, str]],
    val_data: List[Dict[str, str]],
    test_data: List[Dict[str, str]],
    tokenizer: MT5Tokenizer,
    batch_size: int,
    max_length: int = 256,
    input_prefix: str = "rewrite: ",
    num_workers: int = 4
):
    """
    Create DataLoaders for train, validation, and test sets.
    
    Args:
        train_data: Training data
        val_data: Validation data
        test_data: Test data
        tokenizer: MT5 tokenizer
        batch_size: Batch size
        max_length: Maximum sequence length
        input_prefix: Input prefix
        num_workers: Number of DataLoader workers
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    from torch.utils.data import DataLoader
    
    # Create datasets
    train_dataset = TextRewriteDataset(train_data, tokenizer, max_length, input_prefix)
    val_dataset = TextRewriteDataset(val_data, tokenizer, max_length, input_prefix)
    test_dataset = TextRewriteDataset(test_data, tokenizer, max_length, input_prefix)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader
