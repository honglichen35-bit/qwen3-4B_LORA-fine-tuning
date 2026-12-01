"""CPU-only random tiny model; never downloads or substitutes Qwen3-4B weights."""
import tempfile

from _bootstrap import config_parser
from src.data_loader import AssistantCollator, encode_record, load_tokenizer
from src.utils import load_config


def main():
    import json
    from pathlib import Path
    from peft import LoraConfig
    from datasets import Dataset
    from transformers import Qwen3Config, Qwen3ForCausalLM, set_seed
    from trl import SFTConfig
    from src.loss_callback import EpochLossCallback
    from src.trainer import AssistantSFTTrainer
    config = load_config(config_parser(__doc__).parse_args().config)
    tokenizer = load_tokenizer(config)
    records = [{'messages': [{'role': 'system', 'content': 'Helpful.'}, {'role': 'user', 'content': 'Hi'},
                             {'role': 'assistant', 'content': reply}]} for reply in ['Hello.', 'Hello, how are you?']]
    data = Dataset.from_list([encode_record(r, tokenizer)[0] for r in records])
    set_seed(42)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
                                        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                        head_dim=8, tie_word_embeddings=True))
    with tempfile.TemporaryDirectory(prefix='qwen-pipeline-smoke-') as directory:
        args = SFTConfig(output_dir=directory, use_cpu=True, bf16=False, fp16=False,
                         num_train_epochs=2, per_device_train_batch_size=1, gradient_accumulation_steps=2,
                         eval_strategy='epoch', save_strategy='epoch', logging_strategy='epoch',
                         report_to=['tensorboard'], logging_dir=f'{directory}/tensorboard',
                         prediction_loss_only=True, remove_unused_columns=False,
                         dataset_kwargs={'skip_prepare_dataset': True}, max_length=None,
                         metric_for_best_model='eval_loss', greater_is_better=False, save_total_limit=3)
        trainer = AssistantSFTTrainer(model=model, args=args, processing_class=tokenizer,
                                      train_dataset=data, eval_dataset=data, data_collator=AssistantCollator(tokenizer),
                                      peft_config=LoraConfig(r=2, lora_alpha=4, target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
        callback = EpochLossCallback(trainer)
        trainer.add_callback(callback)
        trainer.train()
        assert len(callback.rows) == 2
        assert trainer.state.best_model_checkpoint
        assert list(Path(directory).glob('tensorboard/events.*'))
        assert (Path(directory) / 'checkpoint-1/adapter_model.safetensors').exists()
        assert len(json.loads((Path(directory) / 'epoch_metrics.json').read_text())) == 2
        # Reload optimizer/RNG/callback statistics from a completed epoch.
        resume = f'{directory}/checkpoint-1'
        set_seed(42)
        resumed = AssistantSFTTrainer(model=Qwen3ForCausalLM(model.config), args=args, processing_class=tokenizer,
                                      train_dataset=data, eval_dataset=data, data_collator=AssistantCollator(tokenizer),
                                      peft_config=LoraConfig(r=2, lora_alpha=4, target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
        restored = EpochLossCallback(resumed, resume)
        resumed.add_callback(restored)
        resumed.train(resume_from_checkpoint=resume)
        assert len(restored.rows) == 2
        assert restored.rows[0] == callback.rows[0]
        assert abs(restored.rows[-1]['eval_loss'] - callback.rows[-1]['eval_loss']) < 1e-5
    print('PASS: random tiny CPU pipeline, weighted eval, epoch artifacts and checkpoint resume. NOT Qwen3-4B training results.')


if __name__ == '__main__':
    main()
