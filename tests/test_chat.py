import json

import pytest

from src.chat import ChatSession, adapter_config, system_prompt


def test_training_system_prompt(tmp_path, conversation):
    path = tmp_path / 'train.jsonl'
    path.write_text(json.dumps(conversation, ensure_ascii=False) + '\n', encoding='utf-8')
    config = {'data': {'train_file': str(path)}}
    assert system_prompt(config) == conversation['messages'][0]['content']
    custom = tmp_path / 'system.txt'
    custom.write_text('自定义人设', encoding='utf-8-sig')
    assert system_prompt(config, custom) == '自定义人设'
    path.unlink()
    with pytest.raises(ValueError, match='--system-file'):
        system_prompt(config)


def test_adapter_validation_and_training_revision(tmp_path):
    config = {'model': {'name': 'Qwen/Qwen3-4B', 'revision': 'main'}}
    adapter = tmp_path / 'best_checkpoint'
    adapter.mkdir()
    with pytest.raises(ValueError, match='Incomplete adapter'):
        adapter_config(config, adapter)
    (adapter / 'adapter_model.safetensors').touch()
    (adapter / 'adapter_config.json').write_text(json.dumps({'base_model_name_or_path': 'Qwen/Qwen3-4B'}))
    (tmp_path / 'model_provenance.json').write_text(json.dumps({'model': 'Qwen/Qwen3-4B', 'resolved_revision': 'abc123'}))
    assert adapter_config(config, adapter)['model']['revision'] == 'abc123'
    assert config['model']['revision'] == 'main'
    (adapter / 'adapter_config.json').write_text(json.dumps({'base_model_name_or_path': 'different/model'}))
    with pytest.raises(ValueError, match='base model'):
        adapter_config(config, adapter)


def test_context_retains_system_and_complete_turns(tokenizer):
    session = ChatSession(None, tokenizer, 'Helpful.', context_limit=120, max_new_tokens=16)
    session.messages += [{'role': 'user', 'content': 'old user ' * 30}, {'role': 'assistant', 'content': 'old answer ' * 30}]
    messages, inputs, removed = session.prepare('new input')
    assert removed == 1
    assert [m['role'] for m in messages] == ['system', 'user']
    assert inputs['input_ids'].shape[-1] + 16 <= 120
    text = tokenizer.decode(inputs['input_ids'][0])
    assert text.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n')
    assert len(session.messages) == 3  # preparation doesn't mutate history


def test_overlength_current_input_is_rejected(tokenizer):
    session = ChatSession(None, tokenizer, 'Helpful.', context_limit=64, max_new_tokens=16)
    with pytest.raises(ValueError, match='context budget'):
        session.prepare('long input ' * 200)
    assert len(session.messages) == 1


def test_tiny_lora_generation_and_base_comparison(tokenizer):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM, set_seed
    from peft import LoraConfig, get_peft_model
    set_seed(42)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
                                        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                        head_dim=8, tie_word_embeddings=True))
    model = get_peft_model(model, LoraConfig(r=2, target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
    model.eval()
    session = ChatSession(model, tokenizer, 'Helpful.', context_limit=128, max_new_tokens=2, greedy=True)
    assert isinstance(session.reply('Hi'), str)
    assert [m['role'] for m in session.messages] == ['system', 'user', 'assistant']
    session.set_base(True)
    assert len(session.messages) == 1
    assert isinstance(session.reply('Hi'), str)
    assert all(not layer.disable_adapters for layer in model.modules() if hasattr(layer, 'lora_A'))
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_failed_generation_preserves_history(tokenizer):
    class FailingModel:
        device = 'cpu'

        def generate(self, **kwargs):
            raise ValueError('Generation failed')

    session = ChatSession(FailingModel(), tokenizer, 'Helpful.', context_limit=128, max_new_tokens=2)
    with pytest.raises(ValueError, match='Generation failed'):
        session.reply('Hi')
    assert len(session.messages) == 1
