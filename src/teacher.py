"""Single-device Qwen3.8-27B text QLoRA and offline generation."""
import json
from pathlib import Path

from .data_loader import AssistantCollator
from .distillation import encoded_split, fingerprint, source_identity
from .utils import atomic_json, file_hash


def load_teacher(settings):
    import torch
    from transformers import BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                     bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    return Qwen3_5ForConditionalGeneration.from_pretrained(
        settings['name'], revision=settings['revision'], dtype=torch.bfloat16,
        quantization_config=quantization, device_map={'': torch.cuda.current_device()},
        attn_implementation='sdpa', trust_remote_code=False)


def training_data(config, train, validation, tokenizer):
    limit = config['teacher']['max_length']
    valid = [encoded for _, encoded in encoded_split(validation, tokenizer, limit)]
    held_out = {fingerprint(row['input_ids']) for row in valid}
    training = [encoded for _, encoded in encoded_split(train, tokenizer, limit)
                if fingerprint(encoded['input_ids']) not in held_out]
    if not training:
        raise ValueError('Empty teacher training set after validation exclusion')
    for name, rows in [('train', training), ('validation', valid)]:
        print(name, 'examples:', len(rows), 'max length:', max(len(row['labels']) for row in rows),
              'supervised tokens:', sum(x != -100 for row in rows for x in row['labels']))
    return training, valid


def attach_lora(model, settings):
    from peft import LoraConfig, get_peft_model
    # Keep frozen embeddings in BF16. Non-reentrant checkpointing supports frozen inputs.
    model.requires_grad_(False)
    model.config.text_config.use_cache = False
    adapter = LoraConfig(task_type='CAUSAL_LM', r=settings['rank'], lora_alpha=settings['alpha'],
                         lora_dropout=settings['dropout'], bias='none',
                         target_modules=r'.*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)')
    model = get_peft_model(model, adapter)
    trainable = [name for name, param in model.named_parameters() if param.requires_grad]
    if not trainable or any('.language_model.' not in name or 'lora_' not in name for name in trainable):
        raise RuntimeError('Expected only language LoRA parameters to be trainable')
    model.print_trainable_parameters()
    return model


def train_teacher(config, tokenizer, train, valid, probe=False, resume=None):
    import torch
    from transformers import Trainer, TrainingArguments, set_seed

    class TeacherTrainer(Trainer):
        # One sample per device. Avoid projecting all prompt positions into the 248k vocabulary.
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs['labels']
            positions = torch.where(labels[0, 1:] != -100)[0]
            outputs = model(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'],
                            logits_to_keep=positions, use_cache=False)
            total = torch.nn.functional.cross_entropy(outputs.logits[0].float(), labels[0, positions + 1],
                                                      reduction='sum')
            count = num_items_in_batch if num_items_in_batch is not None else positions.numel()
            loss = total / count
            return (loss, outputs) if return_outputs else loss

    settings = config['teacher']
    output = Path(config['run_dir']) / ('probe' if probe else 'teacher')
    manifest = {'teacher': settings, 'sources': source_identity(config), 'seed': config['seed']}
    if resume:
        resume = Path(resume).resolve()
        if resume.parent != output.resolve() or not (resume / 'trainer_state.json').is_file():
            raise ValueError('Expected a teacher checkpoint in this run')
        if json.loads((output / 'manifest.json').read_text(encoding='utf-8')) != manifest:
            raise ValueError('Teacher inputs or configuration changed')
    elif output.exists() and any(output.iterdir()) and not probe:
        raise FileExistsError('Use --resume with a checkpoint or choose a fresh run_dir')
    set_seed(config['seed'])
    model = attach_lora(load_teacher(settings), settings)
    args = TrainingArguments(
        output_dir=str(output), num_train_epochs=settings['epochs'], max_steps=1 if probe else -1,
        learning_rate=settings['learning_rate'], lr_scheduler_type='cosine', seed=config['seed'],
        gradient_accumulation_steps=1 if probe else settings['gradient_accumulation_steps'],
        per_device_train_batch_size=1, per_device_eval_batch_size=1, bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        remove_unused_columns=False, label_names=['labels'], prediction_loss_only=True,
        eval_strategy='no' if probe else 'epoch', save_strategy='no' if probe else 'epoch',
        save_total_limit=2, load_best_model_at_end=not probe, metric_for_best_model='eval_loss',
        greater_is_better=False, logging_steps=5, report_to='none')
    atomic_json(output / 'manifest.json', manifest)
    trainer = TeacherTrainer(model=model, args=args, data_collator=AssistantCollator(tokenizer),
                             train_dataset=[max(train, key=lambda r: len(r['labels']))] if probe else train,
                             eval_dataset=valid)
    trainer.model_accepts_loss_kwargs = True
    result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    if probe:
        import math
        if not math.isfinite(result.training_loss) or result.training_loss <= 0:
            raise RuntimeError('Invalid probe loss')
        print('One-step probe passed. Peak allocated MiB:', torch.cuda.max_memory_allocated() / 2**20)
        return
    trainer.save_model(str(output / 'best_adapter'))
    atomic_json(output / 'selection.json', {'checkpoint': trainer.state.best_model_checkpoint,
                                             'eval_loss': trainer.state.best_metric})


def generate(config, tokenizer, system, questions, base):
    import torch
    from peft import PeftModel
    from transformers import set_seed
    settings = config['teacher']
    root = Path(config['run_dir'])
    folder = root / ('base_candidates' if base else 'candidates')
    identity = {'teacher': settings, 'sources': source_identity(config), 'seed': config['seed'], 'base': base}
    adapter = root / 'teacher' / 'best_adapter'
    if not base:
        manifest = json.loads((adapter.parent / 'manifest.json').read_text(encoding='utf-8'))
        if manifest != {k: identity[k] for k in ('teacher', 'sources', 'seed')} or not (adapter.parent / 'selection.json').is_file():
            raise ValueError('Teacher training incomplete or inputs changed')
        identity['adapter'] = file_hash(adapter / 'adapter_model.safetensors')
    manifest_file = folder / 'manifest.json'
    if manifest_file.exists() and json.loads(manifest_file.read_text(encoding='utf-8')) != identity:
        raise ValueError('Generation inputs changed. Choose a fresh run_dir')
    atomic_json(manifest_file, identity)
    model = None
    for index, question in enumerate(questions, 1):
        path = folder / (fingerprint(question) + '.json')
        if path.exists():
            continue
        messages = [system, {'role': 'user', 'content': question}]
        inputs = tokenizer.apply_chat_template(messages, tokenize=True, enable_thinking=False,
                                               add_generation_prompt=True, return_dict=True, return_tensors='pt')
        length = inputs['input_ids'].shape[1]
        answer, complete = '', False
        if length + settings['max_new_tokens'] <= settings['max_length']:
            if model is None:
                model = load_teacher(settings)
                if not base:
                    model = PeftModel.from_pretrained(model, str(adapter))
                model.eval()
            set_seed((config['seed'] + int(path.stem[:8], 16)) % 2**32)
            with torch.inference_mode():
                output = model.generate(input_ids=inputs['input_ids'].to(model.device),
                                        attention_mask=inputs['attention_mask'].to(model.device),
                                        max_new_tokens=settings['max_new_tokens'], do_sample=True,
                                        temperature=0.7, top_p=0.8, top_k=20, use_cache=True,
                                        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
            tokens = output[0, length:].tolist()
            complete = bool(tokens and tokens[-1] == tokenizer.eos_token_id)
            answer = tokenizer.decode(tokens[:-1] if complete else tokens, skip_special_tokens=False).strip()
        atomic_json(path, {'question': question, 'answer': answer, 'complete': complete})
        if index == 1 or index % 10 == 0:
            print('Generated', index, '/', len(questions), flush=True)
    print('Candidates ready:', len(questions), folder)
