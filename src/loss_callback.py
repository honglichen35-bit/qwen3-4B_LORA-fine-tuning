import json
import logging
import os
import time
from pathlib import Path

import torch
from transformers import TrainerCallback

from .loss_metrics import TokenLoss, warnings_for, write_metrics
from .utils import atomic_json

logger = logging.getLogger(__name__)


class EpochLossCallback(TrainerCallback):
    def __init__(self, trainer, resume=None):
        self.trainer = trainer
        self.output = Path(trainer.args.output_dir)
        self.rows = []
        if resume:
            # Snapshot is colocated with optimizer/RNG state, so an interrupted
            # subsequent epoch cannot pollute resumed statistics.
            snapshot = Path(resume) / 'epoch_metrics.json'
            if not snapshot.exists():
                raise ValueError('Checkpoint lacks epoch metrics snapshot')
            self.rows = json.loads(snapshot.read_text(encoding='utf-8'))
            write_metrics(self.output, self.rows)

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.started = time.monotonic()
        self.trainer.train_tokens = TokenLoss()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        logger.info('Epoch %s/%s', int(state.epoch or 0) + 1, args.num_train_epochs)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not self.trainer.train_tokens.tokens:
            return
        row = dict(epoch=round(state.epoch, 6), train_loss=self.trainer.train_tokens.mean,
                   eval_loss=metrics['eval_loss'], learning_rate=self.trainer._get_learning_rate(),
                   global_step=state.global_step, epoch_duration_seconds=time.monotonic() - self.started,
                   gpu_memory_peak_mb=torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0)
        self.rows = [r for r in self.rows if r['global_step'] < state.global_step] + [row]
        write_metrics(self.output, self.rows)
        logger.info('Train Loss: %.6f | Validation Loss: %.6f | Learning Rate: %.8f | Epoch Time: %.1fs | GPU Memory: %.1f MB',
                    row['train_loss'], row['eval_loss'], row['learning_rate'], row['epoch_duration_seconds'], row['gpu_memory_peak_mb'])
        for warning in warnings_for(self.rows):
            logger.warning(warning)
        self.trainer.log({f'epoch_metrics/{k}': v for k, v in row.items()})

    def on_log(self, args, state, control, logs=None, **kwargs):
        self.output.mkdir(parents=True, exist_ok=True)
        with (self.output / 'training_log.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'global_step': state.global_step, 'epoch': state.epoch, **(logs or {})}, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())

    def on_save(self, args, state, control, **kwargs):
        checkpoint = self.output / f'checkpoint-{state.global_step}'
        atomic_json(checkpoint / 'epoch_metrics.json', self.rows)
