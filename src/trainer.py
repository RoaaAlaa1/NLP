"""
Training pipeline for text rewriter model.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from pathlib import Path
from typing import Optional, Dict, List
import numpy as np
import json
import gc

from .model import TextRewriterModel
from .evaluator import RewriteEvaluator, compute_perplexity


class Trainer:
    """Trainer for text rewriting model."""
    
    def __init__(
        self,
        model: TextRewriterModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        learning_rate: float = 1e-4,
        warmup_ratio: float = 0.1,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
        gradient_accumulation_steps: int = 8,
        device: str = 'cuda',
        checkpoint_dir: str = 'models/checkpoints',
        log_dir: str = 'logs/tensorboard',
        label_smoothing: float = 0.1,
        early_stopping_patience: int = 5,
        min_delta: float = 0.01
    ):
        """
        Initialize trainer.
        
        Args:
            model: Text rewriter model
            train_loader: Training data loader
            val_loader: Validation data loader
            learning_rate: Learning rate
            warmup_ratio: Warmup steps ratio
            weight_decay: Weight decay for AdamW
            max_grad_norm: Maximum gradient norm for clipping
            gradient_accumulation_steps: Steps for gradient accumulation
            device: Device to use ('cuda' or 'cpu')
            checkpoint_dir: Directory to save checkpoints
            log_dir: Directory for tensorboard logs
            label_smoothing: Label smoothing factor
            early_stopping_patience: Patience for early stopping
            min_delta: Minimum change for early stopping
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.label_smoothing = label_smoothing
        
        # Checkpoint and logging
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir)
        
        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Calculate total training steps
        total_steps = len(train_loader) * 100  # Estimate for scheduler
        warmup_steps = int(total_steps * warmup_ratio)
        
        # Scheduler
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Loss function with label smoothing
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=-100,
            label_smoothing=label_smoothing
        )
        
        # Early stopping
        self.early_stopping_patience = early_stopping_patience
        self.min_delta = min_delta
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        
        # Evaluator
        self.evaluator = RewriteEvaluator()
        
        # Training state
        self.global_step = 0
        self.current_epoch = 0
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}", ncols=100, miniters=10)
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs['loss']
            
            # Scale loss for gradient accumulation
            loss = loss / self.gradient_accumulation_steps
            loss.backward()
            
            total_loss += loss.item() * self.gradient_accumulation_steps
            num_batches += 1
            
            # Gradient accumulation
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                # Clip gradients
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.max_grad_norm
                )
                
                # Update weights
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                
                self.global_step += 1
                
                # Log to tensorboard
                current_lr = self.scheduler.get_last_lr()[0]
                self.writer.add_scalar('train/loss', loss.item() * self.gradient_accumulation_steps, self.global_step)
                self.writer.add_scalar('train/learning_rate', current_lr, self.global_step)
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{total_loss / num_batches:.4f}"
            })
        
        # Clear cache after epoch to free memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
        
        avg_loss = total_loss / num_batches
        return {'loss': avg_loss}
    
    def validate(self, generate_samples: bool = True) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        predictions = []
        references = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating", ncols=100):
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs['loss']
                total_loss += loss.item()
                num_batches += 1
                
                # Generate predictions for first few batches
                if generate_samples and len(predictions) < 100:
                    generated_ids = self.model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        max_length=256,
                        num_beams=3,
                        do_sample=False,
                        early_stopping=True,
                        no_repeat_ngram_size=2
                    )
                    
                    # Decode predictions
                    batch_preds = self.model.tokenizer.batch_decode(
                        generated_ids,
                        skip_special_tokens=True
                    )
                    predictions.extend(batch_preds)
                    
                    # Decode references
                    labels_for_decode = labels.clone()
                    labels_for_decode[labels_for_decode == -100] = self.model.tokenizer.pad_token_id
                    batch_refs = self.model.tokenizer.batch_decode(
                        labels_for_decode,
                        skip_special_tokens=True
                    )
                    references.extend(batch_refs)
        
        avg_loss = total_loss / num_batches
        perplexity = compute_perplexity(avg_loss)
        
        # Compute evaluation metrics
        metrics = {'loss': avg_loss, 'perplexity': perplexity}
        
        if predictions and references:
            eval_metrics = self.evaluator.compute_all_metrics(predictions, references)
            metrics.update(eval_metrics)
        
        return metrics, predictions[:5], references[:5]  # Return sample predictions
    
    def save_checkpoint(self, filename: str, metrics: Optional[Dict] = None):
        """Save model checkpoint."""
        checkpoint_path = self.checkpoint_dir / filename
        
        # Save model
        self.model.save_pretrained(checkpoint_path)
        
        # Save training state
        state = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'best_val_loss': self.best_val_loss,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict()
        }
        
        if metrics:
            state['metrics'] = metrics
        
        torch.save(state, checkpoint_path / 'training_state.pt')
        
        print(f"Checkpoint saved to {checkpoint_path}")
    
    def train(
        self,
        num_epochs: int,
        eval_steps: int = 200,
        save_steps: int = 200,
        logging_steps: int = 50
    ):
        """
        Train the model.
        
        Args:
            num_epochs: Number of epochs to train
            eval_steps: Evaluate every N steps
            save_steps: Save checkpoint every N steps
            logging_steps: Log metrics every N steps
        """
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Total training steps: {len(self.train_loader) * num_epochs}")
        print(f"Device: {self.device}")
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Train epoch
            train_metrics = self.train_epoch()
            
            print(f"\nEpoch {epoch} - Train Loss: {train_metrics['loss']:.4f}")
            
            # Validate
            val_metrics, sample_preds, sample_refs = self.validate(generate_samples=True)
            
            print(f"Epoch {epoch} - Val Loss: {val_metrics['loss']:.4f}, Perplexity: {val_metrics['perplexity']:.2f}")
            if 'bleu' in val_metrics:
                print(f"Epoch {epoch} - BLEU: {val_metrics['bleu']:.2f}, ROUGE-L: {val_metrics['rougeL']:.4f}")
            
            # Print only 1 sample generation
            if sample_preds and sample_preds[0].strip():
                print(f"\nSample: '{sample_preds[0][:80]}' | Expected: '{sample_refs[0][:80]}'\n")
            
            # Log to tensorboard
            self.writer.add_scalar('val/loss', val_metrics['loss'], epoch)
            self.writer.add_scalar('val/perplexity', val_metrics['perplexity'], epoch)
            if 'bleu' in val_metrics:
                self.writer.add_scalar('val/bleu', val_metrics['bleu'], epoch)
                self.writer.add_scalar('val/rougeL', val_metrics['rougeL'], epoch)
            
            # Save checkpoint if best model
            if val_metrics['loss'] < self.best_val_loss - self.min_delta:
                self.best_val_loss = val_metrics['loss']
                self.patience_counter = 0
                self.save_checkpoint('best_model', val_metrics)
                print(f"New best model saved! Val Loss: {self.best_val_loss:.4f}")
            else:
                self.patience_counter += 1
                print(f"No improvement. Patience: {self.patience_counter}/{self.early_stopping_patience}")
            
            # Save periodic checkpoint
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch}', val_metrics)
            
            # Early stopping
            if self.patience_counter >= self.early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break
        
        print(f"\nTraining completed! Best validation loss: {self.best_val_loss:.4f}")
        self.writer.close()
