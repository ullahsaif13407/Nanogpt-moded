"""Main training loop."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional
import time
from pathlib import Path

from ..utils.logging_utils import Logger
from ..utils.checkpoint import save_checkpoint, load_checkpoint
from .distributed import is_main_process, barrier, all_reduce


class Trainer:
    """Trainer for GPT models.

    Args:
        model: Model to train
        optimizer: Optimizer
        train_loader: Training dataloader
        val_loader: Validation dataloader
        config: Training configuration
        dist_config: Distributed configuration
        output_dir: Output directory for checkpoints and logs
        lr_scheduler: Optional learning rate scheduler function
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict[str, Any],
        dist_config: Dict[str, Any],
        output_dir: str,
        lr_scheduler: Optional[callable] = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.output_dir = Path(output_dir)
        self.lr_scheduler = lr_scheduler

        # Distributed settings
        self.is_distributed = dist_config['is_distributed']
        self.rank = dist_config['rank']
        self.world_size = dist_config['world_size']
        self.device = dist_config['device']

        # Training settings
        training_config = config.get('training', {})
        self.total_steps = training_config.get('total_steps', 4050)
        self.gradient_accumulation_steps = training_config.get('gradient_accumulation_steps', 1)
        self.eval_interval = training_config.get('eval_interval', 100)
        self.save_interval = training_config.get('save_interval', 500)
        self.log_interval = training_config.get('log_interval', 10)
        self.mixed_precision = training_config.get('mixed_precision', 'bf16')

        # Move model to device
        self.model = self.model.to(self.device)

        # Wrap model with DDP if multi-GPU
        if self.is_distributed:
            self.model = nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[dist_config['local_rank']],
                gradient_as_bucket_view=True,
                static_graph=True,
            )

        # Mixed precision setup
        self.use_amp = self.mixed_precision in ['bf16', 'fp16']
        if self.use_amp:
            self.scaler = torch.cuda.amp.GradScaler(enabled=(self.mixed_precision == 'fp16'))
            self.amp_dtype = torch.bfloat16 if self.mixed_precision == 'bf16' else torch.float16
        else:
            self.scaler = None
            self.amp_dtype = torch.float32

        # Logging (only on main process)
        self.should_log = is_main_process(self.rank)
        if self.should_log:
            self.logger = Logger(
                log_dir=self.output_dir / 'logs',
                use_wandb=False,  # Can enable later
                config=config,
            )
        else:
            self.logger = None

        # Training state
        self.step = 0
        self.best_val_loss = float('inf')
        self.tokens_seen = 0

    def train(self, resume_from: Optional[str] = None):
        """Run training loop.

        Args:
            resume_from: Optional checkpoint path to resume from
        """
        # Resume from checkpoint if provided
        if resume_from is not None:
            checkpoint = load_checkpoint(
                resume_from,
                self.model,
                self.optimizer,
                device=str(self.device),
            )
            self.step = checkpoint['step']
            self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))

        if self.should_log:
            print(f"\nStarting training from step {self.step}")
            print(f"Total steps: {self.total_steps}")
            print(f"Device: {self.device}")
            print(f"Distributed: {self.is_distributed} (world_size={self.world_size})")
            print(f"Mixed precision: {self.mixed_precision}\n")

        # Training loop
        self.model.train()
        train_iter = iter(self.train_loader)

        while self.step < self.total_steps:
            step_start_time = time.time()

            # Training step
            loss, tokens_processed = self._training_step(train_iter)

            # Update learning rate
            if self.lr_scheduler is not None:
                self.lr_scheduler(self.step)

            # Timing
            step_time = time.time() - step_start_time
            tokens_per_sec = tokens_processed / step_time if step_time > 0 else 0

            # Log
            if self.step % self.log_interval == 0 and self.should_log:
                current_lr = self.optimizer.param_groups[0]['lr']
                metrics = {
                    'train/loss': loss,
                    'train/lr': current_lr,
                    'train/tokens_per_sec': tokens_per_sec,
                    'train/step_time': step_time,
                }
                self.logger.log(metrics, self.step)

                print(
                    f"Step {self.step}/{self.total_steps} | "
                    f"Loss: {loss:.4f} | "
                    f"LR: {current_lr:.6f} | "
                    f"Tokens/sec: {tokens_per_sec:.0f}"
                )

            # Evaluate
            if self.step % self.eval_interval == 0 and self.step > 0:
                val_loss = self.evaluate()

                if self.should_log:
                    self.logger.log({'val/loss': val_loss}, self.step)
                    print(f"Validation loss: {val_loss:.4f}")

                    # Save checkpoint if best
                    is_best = val_loss < self.best_val_loss
                    if is_best:
                        self.best_val_loss = val_loss
                        print(f"New best validation loss: {val_loss:.4f}")

                    # Save checkpoint
                    if self.step % self.save_interval == 0 or is_best:
                        save_checkpoint(
                            model=self.model,
                            optimizer=self.optimizer,
                            step=self.step,
                            config=self.config,
                            checkpoint_dir=self.output_dir / 'checkpoints',
                            is_best=is_best,
                        )

                # Back to training
                self.model.train()

            self.step += 1

        # Final evaluation
        if self.should_log:
            print("\nTraining complete!")
            val_loss = self.evaluate()
            print(f"Final validation loss: {val_loss:.4f}")

            # Save final checkpoint
            save_checkpoint(
                model=self.model,
                optimizer=self.optimizer,
                step=self.step,
                config=self.config,
                checkpoint_dir=self.output_dir / 'checkpoints',
                is_best=False,
            )

            self.logger.finish()

    def _training_step(self, train_iter) -> tuple[float, int]:
        """Perform one training step with gradient accumulation.

        Args:
            train_iter: Training data iterator

        Returns:
            tuple: (loss, tokens_processed)
        """
        total_loss = 0.0
        total_tokens = 0

        for micro_step in range(self.gradient_accumulation_steps):
            # Get batch
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(self.train_loader)
                batch = next(train_iter)

            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)

            # Forward pass with mixed precision
            with torch.cuda.amp.autocast(
                enabled=self.use_amp,
                dtype=self.amp_dtype,
            ):
                _, loss = self.model(input_ids, labels)

            # Scale loss for gradient accumulation
            loss = loss / self.gradient_accumulation_steps

            # Backward pass
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            total_loss += loss.item()
            total_tokens += input_ids.numel()

        # Optimizer step
        if self.use_amp:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

        self.optimizer.zero_grad(set_to_none=True)

        # Aggregate loss across GPUs
        if self.is_distributed:
            loss_tensor = torch.tensor(total_loss, device=self.device)
            all_reduce(loss_tensor)
            total_loss = loss_tensor.item() / self.world_size

        return total_loss, total_tokens

    @torch.no_grad()
    def evaluate(self) -> float:
        """Evaluate on validation set.

        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in self.val_loader:
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)

            # Forward pass
            with torch.cuda.amp.autocast(
                enabled=self.use_amp,
                dtype=self.amp_dtype,
            ):
                _, loss = self.model(input_ids, labels)

            total_loss += loss.item()
            num_batches += 1

            # Limit evaluation batches
            if num_batches >= 100:
                break

        avg_loss = total_loss / num_batches

        # Aggregate across GPUs
        if self.is_distributed:
            loss_tensor = torch.tensor(avg_loss, device=self.device)
            all_reduce(loss_tensor)
            avg_loss = loss_tensor.item() / self.world_size

        return avg_loss
