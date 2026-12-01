"""Weight-free preflight; Linux GPU training or explicitly enabled Windows GPU training."""
import json
import logging
import shutil
from pathlib import Path

from _bootstrap import ROOT, config_parser
from analyze_token_length import analyze
from check_environment import environment
from inspect_dataset import inspect
from verify_assistant_mask import verify
from src.data_loader import load_tokenizer
from src.utils import atomic_json, load_config
from src.runtime import probe_cuda_bf16, require_training_platform


def main():
    parser = config_parser(__doc__)
    parser.add_argument('--preflight-only', action='store_true', help='No model weights or training')
    parser.add_argument('--resume', help='Epoch checkpoint directory')
    parser.add_argument('--allow-windows-training', action='store_true', help='Explicit opt-in on the intended Windows GPU machine')
    args = parser.parse_args()
    if not args.preflight_only:
        require_training_platform(args.allow_windows_training)
    config = load_config(args.config)
    tokenizer = load_tokenizer(config)
    preflight = {'data': inspect(config), 'lengths': analyze(config, tokenizer), 'mask': verify(config, tokenizer)}
    atomic_json(ROOT / 'outputs/preflight.json', preflight)
    if args.preflight_only:
        print(json.dumps(preflight, indent=2))
        return
    gpu_probe = probe_cuda_bf16()
    from peft import LoraConfig
    from trl import SFTConfig
    from src.data_loader import AssistantCollator, prepare_data
    from src.loss_callback import EpochLossCallback
    from src.model_loader import load_model
    from src.trainer import AssistantSFTTrainer
    training = config['training']
    output = Path(training['output_dir'])
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise SystemExit('Output is nonempty; use --resume or a fresh output_dir')
    resume = Path(args.resume).resolve() if args.resume else None
    if resume:
        if resume.parent != output.resolve():
            raise SystemExit('Resume checkpoint must belong to configured output_dir')
        for name in ('optimizer.pt', 'scheduler.pt', 'rng_state.pth', 'epoch_metrics.json', 'adapter_model.safetensors'):
            if not (resume / name).is_file():
                raise SystemExit(f'Incomplete checkpoint: missing {name}')
        state = json.loads((resume / 'trainer_state.json').read_text(encoding='utf-8'))
        if not float(state['epoch']).is_integer():
            raise SystemExit('Resume requires a completed epoch checkpoint')
        original = json.loads((output / 'run_manifest.json').read_text(encoding='utf-8'))
        if original['config'] != config or original['data'] != preflight['data'] or original['tokenizer_template'] != tokenizer.chat_template:
            raise SystemExit('Resume config/data/template differ from original run')
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.StreamHandler(), logging.FileHandler(output / 'training.log', encoding='utf-8')], force=True)
    runtime = environment()
    runtime['gpu_probe'] = gpu_probe
    atomic_json(output / ('resume_environment.json' if resume else 'environment.json'), runtime)
    atomic_json(output / 'run_manifest.json', {'config': config, 'data': preflight['data'],
                                              'tokenizer_template': tokenizer.chat_template})
    train, validation = prepare_data(config, tokenizer)
    sft = SFTConfig(
        **{key: training[key] for key in ('output_dir', 'num_train_epochs', 'per_device_train_batch_size',
                                          'gradient_accumulation_steps', 'learning_rate', 'warmup_ratio', 'weight_decay', 'seed')},
        per_device_eval_batch_size=1, bf16=True, fp16=False, optim='adamw_torch', lr_scheduler_type='cosine',
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        packing=False, max_length=None, dataset_kwargs={'skip_prepare_dataset': True},
        # Labels are already verified. Native True rejects pretokenized datasets
        # and the official Qwen template has no generation tags. Custom collator
        # preserves explicit assistant-only labels; no full-token fallback exists.
        assistant_only_loss=False, remove_unused_columns=False,
        eval_strategy='epoch', save_strategy='epoch', logging_strategy='epoch',
        save_total_limit=3, load_best_model_at_end=False, metric_for_best_model='eval_loss', greater_is_better=False,
        prediction_loss_only=True, report_to=['tensorboard'], logging_dir=str(output / 'tensorboard'),
        dataloader_num_workers=0, save_safetensors=True,
    )
    from transformers import set_seed
    set_seed(training['seed'])
    model = load_model(config)
    if resume:
        provenance = json.loads((output / 'model_provenance.json').read_text(encoding='utf-8'))
        if provenance['resolved_revision'] != getattr(model.config, '_commit_hash', None):
            raise SystemExit('Model revision changed; pin model.revision to the original commit')
    atomic_json(output / 'model_provenance.json', {'model': config['model']['name'],
                                                 'resolved_revision': getattr(model.config, '_commit_hash', None),
                                                 'attention': model.config._attn_implementation,
                                                 'precision': str(model.dtype)})
    trainer = AssistantSFTTrainer(model=model, args=sft, processing_class=tokenizer,
                                  train_dataset=train, eval_dataset=validation,
                                  data_collator=AssistantCollator(tokenizer),
                                  peft_config=LoraConfig(**config['lora'], task_type='CAUSAL_LM', bias='none'))
    trainer.add_callback(EpochLossCallback(trainer, resume))
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    # load_best_model_at_end=False keeps final_adapter semantically the LAST model.
    trainer.save_model(str(output / 'final_adapter'))
    best = trainer.state.best_model_checkpoint
    if not best:
        raise RuntimeError('No best checkpoint recorded')
    destination = output / 'best_checkpoint'
    destination.mkdir(exist_ok=True)
    for source in Path(best).iterdir():
        if source.is_file() and (source.name.startswith('adapter') or source.name in ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'chat_template.jinja')):
            shutil.copy2(source, destination / source.name)
    atomic_json(output / 'checkpoint_selection.json', {'best_checkpoint': best, 'last_global_step': trainer.state.global_step,
                                                     'best_differs_from_final': Path(best).name != f'checkpoint-{trainer.state.global_step}'})


if __name__ == '__main__':
    main()
