"""
Evaluation metrics for text rewriting.
"""

import torch
from sacrebleu.metrics import BLEU
from rouge_score import rouge_scorer
from typing import List, Dict
import numpy as np


class RewriteEvaluator:
    """Evaluator for text rewriting metrics."""
    
    def __init__(self):
        self.bleu = BLEU()
        self.rouge = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    def compute_bleu(self, predictions: List[str], references: List[str]) -> float:
        """
        Compute BLEU score.
        
        Args:
            predictions: List of predicted texts
            references: List of reference texts
            
        Returns:
            BLEU score
        """
        # BLEU expects references as list of lists
        refs = [[ref] for ref in references]
        bleu_score = self.bleu.corpus_score(predictions, refs)
        return bleu_score.score
    
    def compute_rouge(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """
        Compute ROUGE scores.
        
        Args:
            predictions: List of predicted texts
            references: List of reference texts
            
        Returns:
            Dictionary of ROUGE scores
        """
        rouge_scores = {
            'rouge1': [],
            'rouge2': [],
            'rougeL': []
        }
        
        for pred, ref in zip(predictions, references):
            scores = self.rouge.score(ref, pred)
            rouge_scores['rouge1'].append(scores['rouge1'].fmeasure)
            rouge_scores['rouge2'].append(scores['rouge2'].fmeasure)
            rouge_scores['rougeL'].append(scores['rougeL'].fmeasure)
        
        # Average scores
        return {
            'rouge1': np.mean(rouge_scores['rouge1']),
            'rouge2': np.mean(rouge_scores['rouge2']),
            'rougeL': np.mean(rouge_scores['rougeL'])
        }
    
    def compute_all_metrics(
        self,
        predictions: List[str],
        references: List[str]
    ) -> Dict[str, float]:
        """
        Compute all evaluation metrics.
        
        Args:
            predictions: List of predicted texts
            references: List of reference texts
            
        Returns:
            Dictionary of all metrics
        """
        metrics = {}
        
        # BLEU score
        try:
            metrics['bleu'] = self.compute_bleu(predictions, references)
        except Exception as e:
            print(f"Error computing BLEU: {e}")
            metrics['bleu'] = 0.0
        
        # ROUGE scores
        try:
            rouge_scores = self.compute_rouge(predictions, references)
            metrics.update(rouge_scores)
        except Exception as e:
            print(f"Error computing ROUGE: {e}")
            metrics.update({'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0})
        
        return metrics


def compute_perplexity(loss: float) -> float:
    """Compute perplexity from loss."""
    return np.exp(loss)
