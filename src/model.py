"""
Model wrapper for mT5 text rewriting.
"""

import torch
import torch.nn as nn
from transformers import MT5ForConditionalGeneration, MT5Tokenizer, MT5Config
from typing import Optional, Dict


class TextRewriterModel(nn.Module):
    """Wrapper around mT5 for text rewriting."""
    
    def __init__(
        self,
        model_name: str = "google/mt5-base",
        dropout_rate: float = 0.2,
        from_pretrained: bool = True
    ):
        """
        Initialize the model.
        
        Args:
            model_name: Pretrained model name or path
            dropout_rate: Dropout probability
            from_pretrained: Whether to load pretrained weights
        """
        super().__init__()
        
        if from_pretrained:
            self.model = MT5ForConditionalGeneration.from_pretrained(model_name)
            
            # Adjust dropout
            config = self.model.config
            config.dropout_rate = dropout_rate
            
            # Apply dropout to encoder and decoder
            for module in self.model.modules():
                if isinstance(module, nn.Dropout):
                    module.p = dropout_rate
        else:
            config = MT5Config.from_pretrained(model_name)
            config.dropout_rate = dropout_rate
            self.model = MT5ForConditionalGeneration(config)
        
        self.tokenizer = MT5Tokenizer.from_pretrained(model_name)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            input_ids: Input token ids
            attention_mask: Attention mask
            labels: Target token ids (for training)
            
        Returns:
            Dictionary with loss and logits
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        return {
            'loss': outputs.loss if labels is not None else None,
            'logits': outputs.logits
        }
    
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_length: int = 256,
        num_beams: int = 5,
        temperature: float = 0.7,
        repetition_penalty: float = 1.2,
        length_penalty: float = 1.0,
        no_repeat_ngram_size: int = 3,
        top_k: int = 50,
        top_p: float = 0.95,
        **kwargs
    ) -> torch.Tensor:
        """
        Generate text using the model.
        
        Args:
            input_ids: Input token ids
            attention_mask: Attention mask
            max_length: Maximum generation length
            num_beams: Number of beams for beam search
            temperature: Sampling temperature
            repetition_penalty: Penalty for repetition
            length_penalty: Length penalty for beam search
            no_repeat_ngram_size: Size of n-grams that can't be repeated
            top_k: Top-k sampling parameter
            top_p: Nucleus sampling parameter
            
        Returns:
            Generated token ids
        """
        # Remove conflicting parameters from kwargs if present
        kwargs.pop('do_sample', None)
        kwargs.pop('early_stopping', None)
        
        outputs = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            num_beams=num_beams,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            do_sample=False,  # Deterministic for beam search
            early_stopping=True,
            **kwargs
        )
        
        return outputs
    
    def save_pretrained(self, save_directory: str):
        """Save model and tokenizer."""
        self.model.save_pretrained(save_directory)
        self.tokenizer.save_pretrained(save_directory)
    
    @classmethod
    def from_pretrained(cls, model_path: str, dropout_rate: float = 0.2):
        """Load model from checkpoint."""
        model = cls(model_name=model_path, dropout_rate=dropout_rate, from_pretrained=True)
        return model
    
    def get_num_parameters(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.model.parameters())
    
    def get_num_trainable_parameters(self) -> int:
        """Get number of trainable parameters."""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
