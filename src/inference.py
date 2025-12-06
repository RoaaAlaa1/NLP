"""
Inference module for text rewriting.
"""

import torch
from transformers import MT5Tokenizer
from pathlib import Path
from typing import Union, List

from .model import TextRewriterModel


class TextRewriter:
    """Text rewriter for inference."""
    
    def __init__(
        self,
        model_path: str,
        device: str = None,
        max_length: int = 256,
        num_beams: int = 5,
        temperature: float = 0.7,
        repetition_penalty: float = 1.2,
        length_penalty: float = 1.0,
        no_repeat_ngram_size: int = 3,
        top_k: int = 50,
        top_p: float = 0.95
    ):
        """
        Initialize text rewriter.
        
        Args:
            model_path: Path to saved model checkpoint
            device: Device to use ('cuda' or 'cpu')
            max_length: Maximum generation length
            num_beams: Number of beams for beam search
            temperature: Sampling temperature
            repetition_penalty: Penalty for repetition
            length_penalty: Length penalty
            no_repeat_ngram_size: Size of n-grams that can't repeat
            top_k: Top-k sampling
            top_p: Nucleus sampling
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.device = device
        self.max_length = max_length
        self.num_beams = num_beams
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self.length_penalty = length_penalty
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.top_k = top_k
        self.top_p = top_p
        
        # Load model
        print(f"Loading model from {model_path}...")
        self.model = TextRewriterModel.from_pretrained(model_path)
        self.model.to(device)
        self.model.eval()
        
        self.tokenizer = self.model.tokenizer
        
        print(f"Model loaded successfully on {device}")
    
    def rewrite(
        self,
        text: Union[str, List[str]],
        prefix: str = "rewrite: "
    ) -> Union[str, List[str]]:
        """
        Rewrite text(s) into normal tone.
        
        Args:
            text: Input text or list of texts
            prefix: Prefix to add to input
            
        Returns:
            Rewritten text or list of rewritten texts
        """
        # Handle single string
        if isinstance(text, str):
            return self._rewrite_single(text, prefix)
        
        # Handle list of strings
        return self._rewrite_batch(text, prefix)
    
    def _rewrite_single(self, text: str, prefix: str) -> str:
        """Rewrite a single text."""
        # Add prefix
        input_text = prefix + text
        
        # Tokenize
        inputs = self.tokenizer(
            input_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=self.max_length,
                num_beams=self.num_beams,
                temperature=self.temperature,
                repetition_penalty=self.repetition_penalty,
                length_penalty=self.length_penalty,
                no_repeat_ngram_size=self.no_repeat_ngram_size,
                top_k=self.top_k,
                top_p=self.top_p
            )
        
        # Decode
        rewritten_text = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )
        
        return rewritten_text
    
    def _rewrite_batch(self, texts: List[str], prefix: str) -> List[str]:
        """Rewrite a batch of texts."""
        # Add prefix to all texts
        input_texts = [prefix + text for text in texts]
        
        # Tokenize batch
        inputs = self.tokenizer(
            input_texts,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=self.max_length,
                num_beams=self.num_beams,
                temperature=self.temperature,
                repetition_penalty=self.repetition_penalty,
                length_penalty=self.length_penalty,
                no_repeat_ngram_size=self.no_repeat_ngram_size,
                top_k=self.top_k,
                top_p=self.top_p
            )
        
        # Decode all outputs
        rewritten_texts = self.tokenizer.batch_decode(
            outputs,
            skip_special_tokens=True
        )
        
        return rewritten_texts
    
    def rewrite_interactive(self):
        """Interactive rewriting mode."""
        print("\n" + "="*60)
        print("Text Rewriter - Interactive Mode")
        print("="*60)
        print("Enter text to rewrite (or 'quit' to exit)\n")
        
        while True:
            text = input("Input: ")
            
            if text.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not text.strip():
                continue
            
            rewritten = self.rewrite(text)
            print(f"Output: {rewritten}\n")
