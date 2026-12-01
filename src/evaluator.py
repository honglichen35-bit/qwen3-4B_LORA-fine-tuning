import math


def evaluate_adapter(config, adapter):
    from peft import PeftModel
    from trl import SFTConfig
    from .data_loader import AssistantCollator, load_tokenizer, prepare_data
    from .model_loader import load_model
    from .trainer import AssistantSFTTrainer
    tokenizer = load_tokenizer(config)
    _, validation = prepare_data(config, tokenizer)
    model = PeftModel.from_pretrained(load_model(config), adapter)
    args = SFTConfig(output_dir='outputs/evaluation', bf16=True, report_to=[],
                     per_device_eval_batch_size=1, prediction_loss_only=True,
                     dataset_kwargs={'skip_prepare_dataset': True}, max_length=None,
                     remove_unused_columns=False, assistant_only_loss=False)
    trainer = AssistantSFTTrainer(model=model, args=args, processing_class=tokenizer,
                                  train_dataset=validation, eval_dataset=validation,
                                  data_collator=AssistantCollator(tokenizer))
    metrics = trainer.evaluate()
    metrics['assistant_perplexity'] = math.exp(min(metrics['eval_loss'], 700))
    return metrics
