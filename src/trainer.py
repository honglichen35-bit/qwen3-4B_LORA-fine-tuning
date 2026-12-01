import torch.nn.functional as F
from trl import SFTTrainer

from .loss_metrics import TokenLoss


def causal_nll(logits, labels):
    """Summed CE in FP32; causal shift and ignore mask shared by train/eval."""
    targets = labels[:, 1:].contiguous().view(-1)
    predictions = logits[:, :-1, :].contiguous().view(-1, logits.shape[-1])
    count = int((targets != -100).sum().item())
    if count == 0:
        raise ValueError('No assistant tokens; stopping')
    # Chunk FP32 conversion to avoid allocating a full FP32 vocabulary tensor.
    total = sum(F.cross_entropy(predictions[i:i+128].float(), targets[i:i+128],
                                ignore_index=-100, reduction='sum')
                for i in range(0, targets.numel(), 128))
    return total, count


class AssistantSFTTrainer(SFTTrainer):
    def log(self, logs, start_time=None):
        logs = dict(logs)
        # Native Trainer summaries average optimizer steps. Keep those clearly
        # separate from the authoritative token-weighted epoch metrics.
        if 'loss' in logs:
            logs['optimizer_step_loss'] = logs.pop('loss')
        if 'train_loss' in logs:
            logs['trainer_summary_loss'] = logs.pop('train_loss')
        return super().log(logs, start_time)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.accelerator.num_processes != 1:
            raise ValueError('This implementation is validated for one GPU/process only')
        # Trainer provides valid-token count over each accumulation group and
        # skips its extra gradient_accumulation division with this flag.
        self.model_accepts_loss_kwargs = True
        self.train_tokens = TokenLoss()
        self.eval_tokens = TokenLoss()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs['labels']
        outputs = model(**{k: v for k, v in inputs.items() if k != 'labels'}, use_cache=False)
        total, count = causal_nll(outputs.logits, labels)
        accumulator = self.train_tokens if model.training else self.eval_tokens
        accumulator.add(total.detach().item(), count)
        denominator = num_items_in_batch if model.training and num_items_in_batch is not None else count
        loss = total / denominator
        return (loss, outputs) if return_outputs else loss

    def evaluation_loop(self, *args, **kwargs):
        self.eval_tokens = TokenLoss()
        result = super().evaluation_loop(*args, **kwargs)
        prefix = kwargs.get('metric_key_prefix', 'eval')
        # Replace sample/batch-averaged loss before logging, callbacks and best selection.
        result.metrics[f'{prefix}_loss'] = self.eval_tokens.mean
        result.metrics[f'{prefix}_assistant_tokens'] = self.eval_tokens.tokens
        return result
