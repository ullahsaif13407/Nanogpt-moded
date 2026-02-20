"""Main training loop with multi-stage curriculum scheduling.

Supports:
  - Real batch size scheduling (rebuild dataloader at stage boundaries)
  - Sequence length scheduling (update dataloader and model block_size)
  - MTP weight scheduling with linear decay within stages
  - Sliding window size scheduling per stage
  - Interleaved optimizer steps for NorMuonAdam
  - YaRN RoPE rescaling on window size transitions
"""

import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional, List
import time
from pathlib import Path

from ..utils.logging_utils import Logger
from ..utils.checkpoint import save_checkpoint, load_checkpoint
from .distributed import is_main_process, barrier, all_reduce


class StageScheduler:
    """Manages training stage transitions and per-stage parameters.

    Parses the stage list from config and provides lookup of current
    stage properties based on the global step counter.

    Args:
        stages: List of stage dicts from config, each containing:
            name, start_step, end_step, batch_size, seq_len, lr_mul,
            ws_short, ws_long, mtp_weights
    """

    def __init__(self, stages: List[Dict[str, Any]]):
        if not stages:
            raise ValueError("At least one training stage must be defined")
        self.stages = stages
        self._current_idx = 0

    def get_stage_for_step(self, step: int) -> Dict[str, Any]:
        """Return the stage dict that contains the given step.

        Args:
            step: Global training step

        Returns:
            Stage configuration dictionary
        """
        for stage in self.stages:
            if stage['start_step'] <= step < stage['end_step']:
                return stage
        # If step is past all stages, return the last one
        return self.stages[-1]

    def get_stage_index(self, step: int) -> int:
        """Return the index of the stage that contains the given step.

        Args:
            step: Global training step

        Returns:
            Stage index (0-based)
        """
        for i, stage in enumerate(self.stages):
            if stage['start_step'] <= step < stage['end_step']:
                return i
        return len(self.stages) - 1

    def stage_changed(self, step: int) -> bool:
        """Check whether the step is the first step of a new stage.

        Updates internal tracking and returns True exactly once per
        stage transition.

        Args:
            step: Global training step

        Returns:
            True if this step crosses into a new stage
        """
        new_idx = self.get_stage_index(step)
        if new_idx != self._current_idx:
            self._current_idx = new_idx
            return True
        return False

    def get_mtp_weights(self, step: int) -> List[float]:
        """Compute MTP weights for a given step with linear decay.

        The last weight in the stage's mtp_weights list decays linearly
        to 0 over the duration of the stage. Earlier weights stay constant.

        Stage 1: mtp_weights = [1.0, 0.5, 0.25] -- third decays linearly to 0
        Stage 2: mtp_weights = [1.0, 0.5]        -- second decays linearly to 0
        Stage 3+: mtp_weights = [1.0]             -- no decay

        Args:
            step: Global training step

        Returns:
            List of MTP weight floats
        """
        stage = self.get_stage_for_step(step)
        base_weights = list(stage.get('mtp_weights', [1.0]))

        if len(base_weights) <= 1:
            return base_weights

        # Compute progress within the stage [0, 1]
        stage_len = stage['end_step'] - stage['start_step']
        if stage_len <= 0:
            return base_weights
        progress = (step - stage['start_step']) / stage_len
        progress = max(0.0, min(1.0, progress))

        # Linearly decay the last weight to 0
        result = base_weights[:]
        result[-1] = base_weights[-1] * (1.0 - progress)
        return result


def apply_yarn_rescaling(model: nn.Module, old_ws_long: int, new_ws_long: int, block_size: int = 128):
    """Apply YaRN RoPE rescaling when sliding window sizes change.

    Adjusts the inverse frequency buffers inside RotaryPositionalEmbedding
    modules using the YaRN interpolation formula:

        scaling_factor = old_window / new_window
        interpolation_weight = clamp((rotation_dim_idx - alpha) / (beta - alpha), 0, 1)
        inv_freq *= scaling_factor + interpolation_weight * (1 - scaling_factor)

    With alpha=1, beta=32.

    Args:
        model: The GPT model (may be wrapped in DDP)
        old_ws_long: Previous long window size (in blocks of ``block_size`` tokens)
        new_ws_long: New long window size (in blocks of ``block_size`` tokens)
        block_size: Number of tokens per window block (default 128)
    """
    if old_ws_long == new_ws_long or old_ws_long == 0:
        return

    alpha = 1.0
    beta = 32.0
    scaling_factor = old_ws_long / new_ws_long

    # Unwrap DDP if necessary
    raw_model = model.module if hasattr(model, 'module') else model

    for module in raw_model.modules():
        # Look for RotaryPositionalEmbedding instances
        if hasattr(module, 'inv_freq') and hasattr(module, '_precompute_freqs'):
            inv_freq = module.inv_freq  # shape: (dim/2,)
            dim_half = inv_freq.shape[0]

            # rotation_dim_indices: [0, 1, 2, ..., dim/2-1]
            rotation_indices = torch.arange(dim_half, device=inv_freq.device, dtype=inv_freq.dtype)

            # Interpolation weight per dimension
            interp_weight = ((rotation_indices - alpha) / (beta - alpha)).clamp(0.0, 1.0)

            # Apply YaRN scaling
            scale = scaling_factor + interp_weight * (1.0 - scaling_factor)
            module.inv_freq.data.mul_(scale)

            # Recompute cached cos/sin after modifying frequencies
            module._precompute_freqs(module.max_seq_len)


class Trainer:
    """Trainer for GPT models with multi-stage curriculum scheduling.

    Implements real batch size switching, sequence length scheduling,
    MTP weight decay, sliding window scheduling, interleaved Adam steps,
    and YaRN RoPE rescaling at stage boundaries.

    Args:
        model: Model to train
        optimizer: Optimizer (supports NorMuonAdam interleaved steps)
        train_loader: Initial training dataloader
        val_loader: Initial validation dataloader
        config: Full training configuration
        dist_config: Distributed configuration
        output_dir: Output directory for checkpoints and logs
        lr_scheduler: Optional learning rate scheduler function
        data_path: Path to dataset (needed to rebuild dataloaders)
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict[str, Any],
        dist_config: Dict[str, Any],
        output_dir: str,
        lr_scheduler: Optional[callable] = None,
        data_path: Optional[str] = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.output_dir = Path(output_dir)
        self.lr_scheduler = lr_scheduler
        self.data_path = data_path

        # Distributed settings
        self.is_distributed = dist_config['is_distributed']
        self.rank = dist_config['rank']
        self.world_size = dist_config['world_size']
        self.device = dist_config['device']
        self.local_rank = dist_config.get('local_rank', 0)

        # Training settings
        training_config = config.get('training', {})
        self.total_steps = training_config.get('total_steps', 1530)
        self.gradient_accumulation_steps = training_config.get('gradient_accumulation_steps', 1)
        self.eval_interval = training_config.get('eval_interval', 100)
        self.save_interval = training_config.get('save_interval', 500)
        self.log_interval = training_config.get('log_interval', 10)
        self.mixed_precision = training_config.get('mixed_precision', 'bf16')

        # Data config (for rebuilding loaders)
        data_config = config.get('data', {})
        self._data_num_workers = data_config.get('num_workers', 4)
        self._data_pin_memory = data_config.get('pin_memory', True)
        self._data_prefetch_factor = data_config.get('prefetch_factor', 2)
        if self.data_path is None:
            self.data_path = data_config.get('dataset_path', 'data/fineweb10B')

        # Stage scheduler
        stages = training_config.get('stages', [])
        self.stage_scheduler = StageScheduler(stages)

        # Track current stage properties for detecting transitions
        initial_stage = self.stage_scheduler.get_stage_for_step(0)
        self._current_batch_size = initial_stage.get('batch_size', 8)
        self._current_seq_len = initial_stage.get('seq_len', 896)
        self._current_ws_short = initial_stage.get('ws_short', 1)
        self._current_ws_long = initial_stage.get('ws_long', 3)

        # Detect if optimizer is NorMuonAdam for interleaved stepping
        self._is_normuon_adam = hasattr(optimizer, 'normuon_params')

        # Move model to device
        self.model = self.model.to(self.device)

        # Wrap model with DDP if multi-GPU
        if self.is_distributed:
            self.model = nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[self.local_rank],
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
                use_wandb=False,
                config=config,
            )
        else:
            self.logger = None

        # Training state
        self.step = 0
        self.best_val_loss = float('inf')
        self.tokens_seen = 0

    def _rebuild_dataloader(self, batch_size: int, seq_len: int, split: str = 'train') -> DataLoader:
        """Rebuild a dataloader with new batch size and/or sequence length.

        Args:
            batch_size: New batch size
            seq_len: New sequence length
            split: Data split ('train' or 'val')

        Returns:
            New DataLoader instance
        """
        from ..data.fineweb import create_fineweb_dataloader

        return create_fineweb_dataloader(
            data_path=self.data_path,
            block_size=seq_len,
            batch_size=batch_size,
            split=split,
            num_workers=self._data_num_workers,
            pin_memory=self._data_pin_memory,
            prefetch_factor=self._data_prefetch_factor,
            distributed=self.is_distributed,
            world_size=self.world_size,
            rank=self.rank,
            seed=42,
            shuffle=(split == 'train'),
        )

    def _update_model_block_size(self, new_seq_len: int):
        """Update the model's block_size when sequence length changes.

        Args:
            new_seq_len: New maximum sequence length
        """
        raw_model = self.model.module if hasattr(self.model, 'module') else self.model
        raw_model.config.block_size = new_seq_len

    def _handle_stage_transition(self, step: int):
        """Check for and handle stage transitions.

        At stage boundaries this method:
          1. Logs the transition
          2. Rebuilds dataloaders if batch_size or seq_len changed
          3. Updates model block_size if seq_len changed
          4. Applies YaRN RoPE rescaling if sliding window size changed
          5. Updates tracked current-stage properties

        Args:
            step: Current global training step

        Returns:
            True if the dataloader was rebuilt (caller must refresh iterator)
        """
        if not self.stage_scheduler.stage_changed(step):
            return False

        new_stage = self.stage_scheduler.get_stage_for_step(step)
        new_batch_size = new_stage.get('batch_size', self._current_batch_size)
        new_seq_len = new_stage.get('seq_len', self._current_seq_len)
        new_ws_short = new_stage.get('ws_short', self._current_ws_short)
        new_ws_long = new_stage.get('ws_long', self._current_ws_long)

        if self.should_log:
            print(
                f"\n{'='*60}\n"
                f"Stage transition at step {step}: -> {new_stage['name']}\n"
                f"  batch_size: {self._current_batch_size} -> {new_batch_size}\n"
                f"  seq_len:    {self._current_seq_len} -> {new_seq_len}\n"
                f"  ws_short:   {self._current_ws_short} -> {new_ws_short}\n"
                f"  ws_long:    {self._current_ws_long} -> {new_ws_long}\n"
                f"  mtp_weights: {new_stage.get('mtp_weights', [1.0])}\n"
                f"  lr_mul:     {new_stage.get('lr_mul', 1.0)}\n"
                f"{'='*60}\n"
            )

        dataloader_changed = False

        # Rebuild dataloaders if batch size or sequence length changed
        if new_batch_size != self._current_batch_size or new_seq_len != self._current_seq_len:
            self.train_loader = self._rebuild_dataloader(new_batch_size, new_seq_len, split='train')
            self.val_loader = self._rebuild_dataloader(new_batch_size, new_seq_len, split='val')
            dataloader_changed = True

            if self.should_log:
                print(f"  Rebuilt dataloaders: batch_size={new_batch_size}, seq_len={new_seq_len}")

        # Update model block_size if sequence length changed
        if new_seq_len != self._current_seq_len:
            self._update_model_block_size(new_seq_len)
            if self.should_log:
                print(f"  Updated model block_size to {new_seq_len}")

        # Apply YaRN RoPE rescaling if window sizes changed
        if new_ws_long != self._current_ws_long:
            apply_yarn_rescaling(
                self.model,
                old_ws_long=self._current_ws_long,
                new_ws_long=new_ws_long,
            )
            if self.should_log:
                print(f"  Applied YaRN RoPE rescaling: ws_long {self._current_ws_long} -> {new_ws_long}")

        # Update tracked state
        self._current_batch_size = new_batch_size
        self._current_seq_len = new_seq_len
        self._current_ws_short = new_ws_short
        self._current_ws_long = new_ws_long

        return dataloader_changed

    def train(self, resume_from: Optional[str] = None):
        """Run training loop with stage-aware scheduling.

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
            print(f"Mixed precision: {self.mixed_precision}")
            print(f"Interleaved Adam: {self._is_normuon_adam}\n")

            initial_stage = self.stage_scheduler.get_stage_for_step(self.step)
            print(f"Initial stage: {initial_stage['name']}")
            print(f"  batch_size={self._current_batch_size}, seq_len={self._current_seq_len}")
            print(f"  ws_short={self._current_ws_short}, ws_long={self._current_ws_long}")
            print(f"  mtp_weights={initial_stage.get('mtp_weights', [1.0])}\n")

        # If resuming into a non-initial stage, rebuild loaders for the correct stage
        if self.step > 0:
            stage = self.stage_scheduler.get_stage_for_step(self.step)
            stage_bs = stage.get('batch_size', self._current_batch_size)
            stage_sl = stage.get('seq_len', self._current_seq_len)
            if stage_bs != self._current_batch_size or stage_sl != self._current_seq_len:
                self.train_loader = self._rebuild_dataloader(stage_bs, stage_sl, 'train')
                self.val_loader = self._rebuild_dataloader(stage_bs, stage_sl, 'val')
                self._update_model_block_size(stage_sl)
                self._current_batch_size = stage_bs
                self._current_seq_len = stage_sl
            self._current_ws_short = stage.get('ws_short', self._current_ws_short)
            self._current_ws_long = stage.get('ws_long', self._current_ws_long)
            # Sync stage scheduler internal index
            self.stage_scheduler._current_idx = self.stage_scheduler.get_stage_index(self.step)

        # Training loop
        self.model.train()
        train_iter = iter(self.train_loader)

        while self.step < self.total_steps:
            # Check for stage transitions (may rebuild dataloaders)
            dataloader_changed = self._handle_stage_transition(self.step)
            if dataloader_changed:
                train_iter = iter(self.train_loader)

            step_start_time = time.time()

            # Compute MTP weights for this step
            mtp_weights = self.stage_scheduler.get_mtp_weights(self.step)

            # Get current window sizes for the model forward pass
            current_stage = self.stage_scheduler.get_stage_for_step(self.step)

            # Training step
            loss, tokens_processed = self._training_step(
                train_iter,
                mtp_weights=mtp_weights,
                ws_short=self._current_ws_short,
                ws_long=self._current_ws_long,
            )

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
                    'train/batch_size': self._current_batch_size,
                    'train/seq_len': self._current_seq_len,
                    'train/ws_short': self._current_ws_short,
                    'train/ws_long': self._current_ws_long,
                    'train/stage': self.stage_scheduler.get_stage_index(self.step),
                }
                # Log MTP weights
                for i, w in enumerate(mtp_weights):
                    metrics[f'train/mtp_weight_{i}'] = w

                self.logger.log(metrics, self.step)

                stage_name = current_stage['name']
                print(
                    f"Step {self.step}/{self.total_steps} [{stage_name}] | "
                    f"Loss: {loss:.4f} | "
                    f"LR: {current_lr:.6f} | "
                    f"Tokens/sec: {tokens_per_sec:.0f} | "
                    f"BS: {self._current_batch_size} SL: {self._current_seq_len}"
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

    def _training_step(
        self,
        train_iter,
        mtp_weights: Optional[List[float]] = None,
        ws_short: int = 1,
        ws_long: int = 3,
    ) -> tuple:
        """Perform one training step with gradient accumulation.

        Supports passing MTP weights and sliding window sizes to the
        model's forward method when available.

        For NorMuonAdam, uses interleaved stepping: do_adam=True on odd
        steps, do_adam=False on even steps.

        Args:
            train_iter: Training data iterator
            mtp_weights: Multi-token prediction weight schedule
            ws_short: Short sliding window size (in blocks of 128 tokens)
            ws_long: Long sliding window size (in blocks of 128 tokens)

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

            # Build forward kwargs for model
            forward_kwargs = {}
            if mtp_weights is not None:
                forward_kwargs['mtp_weights'] = mtp_weights
            forward_kwargs['ws_short'] = ws_short
            forward_kwargs['ws_long'] = ws_long

            # Forward pass with mixed precision
            with torch.cuda.amp.autocast(
                enabled=self.use_amp,
                dtype=self.amp_dtype,
            ):
                # Try forward with extended kwargs; fall back to basic signature
                try:
                    _, loss = self.model(input_ids, labels, **forward_kwargs)
                except TypeError:
                    # Model does not accept extended kwargs yet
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

        # Optimizer step (with interleaved Adam for NorMuonAdam)
        if self._is_normuon_adam:
            # NorMuonAdam is not a torch.optim.Optimizer subclass, so we
            # call step() directly. GradScaler is not compatible here but
            # bf16 training uses GradScaler(enabled=False) anyway.
            do_adam = (self.step % 2 == 1)  # Adam on odd steps
            self.optimizer.step(do_adam=do_adam)
            if self.scaler is not None:
                self.scaler.update()
        else:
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

        avg_loss = total_loss / max(num_batches, 1)

        # Aggregate across GPUs
        if self.is_distributed:
            loss_tensor = torch.tensor(avg_loss, device=self.device)
            all_reduce(loss_tensor)
            avg_loss = loss_tensor.item() / self.world_size

        return avg_loss
