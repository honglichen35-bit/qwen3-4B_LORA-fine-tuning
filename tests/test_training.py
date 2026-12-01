"""Small CPU integration checks for normalization and evaluation semantics."""
import copy

import pytest


def test_accumulated_gradient_matches_joint_batch():
    torch = pytest.importorskip('torch')
    from src.trainer import causal_nll
    torch.manual_seed(42)
    layer = torch.nn.Linear(5, 7, bias=False)
    accumulated = copy.deepcopy(layer)
    x = torch.randn(2, 4, 5)
    labels = torch.tensor([[-100, 1, -100, -100], [-100, 2, 3, 4]])
    total, count = causal_nll(layer(x), labels)
    (total / count).backward()
    for i in range(2):
        subtotal, _ = causal_nll(accumulated(x[i:i+1]), labels[i:i+1])
        (subtotal / count).backward()
    assert torch.allclose(layer.weight.grad, accumulated.weight.grad, atol=1e-7)


def test_trainer_eval_uses_token_weighting(tmp_path):
    torch = pytest.importorskip('torch')
    from datasets import Dataset
    from transformers import Qwen3Config, Qwen3ForCausalLM, Trainer
    from trl import SFTConfig
    from src.data_loader import AssistantCollator
    from src.trainer import AssistantSFTTrainer, causal_nll
    from src.loss_metrics import TokenLoss
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({'<pad>': 0, '<eos>': 1, 'a': 2, 'b': 3, '<unk>': 4}, unk_token='<unk>')),
                                       pad_token='<pad>', eos_token='<eos>', unk_token='<unk>')
    tokenizer.chat_template = '{{ messages }}'
    rows = [{'input_ids': [2, 3, 1], 'attention_mask': [1, 1, 1], 'labels': [-100, -100, 1]},
            {'input_ids': [3, 2, 3, 1], 'attention_mask': [1, 1, 1, 1], 'labels': [-100, 2, 3, 1]}]
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=5, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                                        num_attention_heads=1, num_key_value_heads=1, head_dim=8))
    model.eval()
    expected = TokenLoss()
    with torch.no_grad():
        for row in rows:
            total, count = causal_nll(model(input_ids=torch.tensor([row['input_ids']])).logits, torch.tensor([row['labels']]))
            expected.add(total.item(), count)
    args = SFTConfig(output_dir=str(tmp_path), use_cpu=True, bf16=False, report_to=[], per_device_eval_batch_size=1,
                     prediction_loss_only=True, remove_unused_columns=False, dataset_kwargs={'skip_prepare_dataset': True}, max_length=None)
    trainer = AssistantSFTTrainer(model=model, args=args, train_dataset=Dataset.from_list(rows), eval_dataset=Dataset.from_list(rows),
                                  processing_class=tokenizer, data_collator=AssistantCollator(tokenizer))
    result = trainer.evaluate()
    assert isinstance(trainer, Trainer)
    assert result['eval_assistant_tokens'] == 4
    assert result['eval_loss'] == pytest.approx(expected.mean, abs=1e-6)


def test_trainer_accumulation_normalization(tmp_path):
    torch = pytest.importorskip('torch')
    from datasets import Dataset
    from transformers import Qwen3Config, Qwen3ForCausalLM, PreTrainedTokenizerFast
    from trl import SFTConfig
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from src.trainer import AssistantSFTTrainer
    from src.data_loader import AssistantCollator
    torch.manual_seed(42)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({'<pad>': 0, '<eos>': 1, 'a': 2, 'b': 3, '<unk>': 4}, unk_token='<unk>')),
                                       pad_token='<pad>', eos_token='<eos>', unk_token='<unk>')
    tokenizer.chat_template = '{{ messages }}'
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=5, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                                        num_attention_heads=1, num_key_value_heads=1, head_dim=8))
    second = copy.deepcopy(model)
    data = Dataset.from_list([
        {'input_ids': [2, 3, 1], 'attention_mask': [1, 1, 1], 'labels': [-100, -100, 1]},
        {'input_ids': [3, 2, 3, 1], 'attention_mask': [1, 1, 1, 1], 'labels': [-100, 2, 3, 1]},
        {'input_ids': [2, 1], 'attention_mask': [1, 1], 'labels': [-100, 1]},
    ])
    # Three records also exercise the final incomplete accumulation group.
    for batch, accumulation, instance in [(2, 1, model), (1, 2, second)]:
        args = SFTConfig(output_dir=str(tmp_path / str(batch)), use_cpu=True, bf16=False, report_to=[],
                         per_device_train_batch_size=batch, gradient_accumulation_steps=accumulation,
                         num_train_epochs=1, save_strategy='no', logging_strategy='no',
                         max_grad_norm=0.0, optim='sgd', learning_rate=0.01,
                         lr_scheduler_type='constant', weight_decay=0.0, seed=42,
                         remove_unused_columns=False, dataset_kwargs={'skip_prepare_dataset': True}, max_length=None)
        trainer = AssistantSFTTrainer(model=instance, args=args, train_dataset=data,
                                      processing_class=tokenizer, data_collator=AssistantCollator(tokenizer))
        trainer.train()
    for original, accumulated in zip(model.parameters(), second.parameters()):
        assert torch.allclose(original, accumulated, atol=1e-6)
