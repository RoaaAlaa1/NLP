"""
Data augmentation strategies for expanding the training dataset.
"""

import random
import nltk
from nltk.corpus import wordnet
from typing import List, Optional
import re

# Download required NLTK data
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger', quiet=True)


class TextAugmenter:
    """Augment text data using various strategies."""
    
    def __init__(self, seed: int = 42):
        random.seed(seed)
        self.seed = seed
    
    def augment(self, text: str, target: str, num_augmentations: int = 5) -> List[tuple]:
        """
        Generate multiple augmented versions of the input text.
        
        Args:
            text: Original input text
            target: Target rewritten text
            num_augmentations: Number of augmented samples to generate
            
        Returns:
            List of (augmented_text, target) tuples
        """
        augmented_samples = []
        
        # Original pair
        augmented_samples.append((text, target))
        
        # Generate augmentations
        for i in range(num_augmentations):
            # Apply different augmentation strategies
            if i % 3 == 0:
                aug_text = self.synonym_replacement(text, n=2)
            elif i % 3 == 1:
                aug_text = self.random_deletion(text, p=0.1)
            else:
                aug_text = self.random_swap(text, n=2)
            
            # Only add if augmentation produced different text
            if aug_text != text and aug_text.strip():
                augmented_samples.append((aug_text, target))
        
        return augmented_samples
    
    def synonym_replacement(self, text: str, n: int = 2) -> str:
        """
        Replace n random words with their synonyms.
        
        Args:
            text: Input text
            n: Number of words to replace
            
        Returns:
            Augmented text
        """
        words = text.split()
        
        if len(words) < 3:
            return text
        
        # Find words that can be replaced
        replaceable_indices = []
        for i, word in enumerate(words):
            if len(word) > 3 and word.isalpha():
                replaceable_indices.append(i)
        
        if not replaceable_indices:
            return text
        
        # Randomly select n words to replace
        n = min(n, len(replaceable_indices))
        indices_to_replace = random.sample(replaceable_indices, n)
        
        new_words = words.copy()
        for idx in indices_to_replace:
            word = words[idx]
            synonyms = self.get_synonyms(word)
            if synonyms:
                # Replace with a random synonym
                new_words[idx] = random.choice(synonyms)
        
        return ' '.join(new_words)
    
    def get_synonyms(self, word: str) -> List[str]:
        """Get synonyms for a word using WordNet."""
        synonyms = set()
        
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                synonym = lemma.name().replace('_', ' ')
                if synonym.lower() != word.lower() and synonym.isalpha():
                    synonyms.add(synonym)
        
        return list(synonyms)
    
    def random_deletion(self, text: str, p: float = 0.1) -> str:
        """
        Randomly delete words with probability p.
        
        Args:
            text: Input text
            p: Probability of deleting each word
            
        Returns:
            Augmented text
        """
        words = text.split()
        
        # If only one word, don't delete
        if len(words) <= 2:
            return text
        
        new_words = []
        for word in words:
            if random.random() > p:
                new_words.append(word)
        
        # If all words were deleted, return original
        if not new_words:
            return text
        
        return ' '.join(new_words)
    
    def random_swap(self, text: str, n: int = 2) -> str:
        """
        Randomly swap n pairs of words.
        
        Args:
            text: Input text
            n: Number of swaps to perform
            
        Returns:
            Augmented text
        """
        words = text.split()
        
        if len(words) < 2:
            return text
        
        new_words = words.copy()
        
        for _ in range(n):
            if len(new_words) >= 2:
                idx1, idx2 = random.sample(range(len(new_words)), 2)
                new_words[idx1], new_words[idx2] = new_words[idx2], new_words[idx1]
        
        return ' '.join(new_words)
    
    def random_insertion(self, text: str, n: int = 1) -> str:
        """
        Randomly insert n synonym words at random positions.
        
        Args:
            text: Input text
            n: Number of insertions
            
        Returns:
            Augmented text
        """
        words = text.split()
        
        if len(words) < 2:
            return text
        
        new_words = words.copy()
        
        for _ in range(n):
            # Pick a random word and get its synonym
            random_word = random.choice([w for w in words if w.isalpha() and len(w) > 3])
            synonyms = self.get_synonyms(random_word)
            
            if synonyms:
                synonym = random.choice(synonyms)
                # Insert at random position
                insert_pos = random.randint(0, len(new_words))
                new_words.insert(insert_pos, synonym)
        
        return ' '.join(new_words)
    
    def paraphrase_simple(self, text: str) -> str:
        """
        Simple paraphrasing by combining augmentation techniques.
        
        Args:
            text: Input text
            
        Returns:
            Paraphrased text
        """
        # Apply multiple augmentations
        text = self.synonym_replacement(text, n=3)
        text = self.random_swap(text, n=1)
        
        return text


def augment_dataset(samples: List[tuple], target_size: int, seed: int = 42) -> List[tuple]:
    """
    Augment a dataset to reach target size.
    
    Args:
        samples: List of (text, target) tuples
        target_size: Desired number of samples
        seed: Random seed
        
    Returns:
        Augmented list of (text, target) tuples
    """
    # Handle empty samples
    if not samples:
        print("\nError: No samples to augment!")
        return []
    
    augmenter = TextAugmenter(seed=seed)
    augmented_data = []
    
    current_size = len(samples)
    if current_size == 0:
        return []
    
    augmentations_per_sample = max(1, (target_size - current_size) // current_size)
    
    for text, target in samples:
        # Add original
        augmented_data.append((text, target))
        
        # Generate augmentations
        augmented = augmenter.augment(text, target, num_augmentations=augmentations_per_sample)
        
        # Add augmented samples (skip first one as it's the original)
        augmented_data.extend(augmented[1:])
    
    # If we still need more samples, keep augmenting
    while len(augmented_data) < target_size:
        original_text, target = random.choice(samples)
        aug_text = augmenter.synonym_replacement(original_text, n=random.randint(1, 3))
        if aug_text != original_text:
            augmented_data.append((aug_text, target))
    
    # Shuffle and limit to target size
    random.shuffle(augmented_data)
    return augmented_data[:target_size]
