import json

import pytest

from src.chat import ChatSession, adapter_config, has_degenerate_repetition, system_prompt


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


def test_generated_tokens_eos_and_decoding_controls(tokenizer):
    import torch

    class FixedModel:
        device = 'cpu'

        def generate(self, **kwargs):
            self.kwargs = kwargs
            ids = tokenizer.encode('陪你陪你陪你', add_special_tokens=False) + [tokenizer.eos_token_id]
            return torch.cat([kwargs['input_ids'], torch.tensor([ids])], dim=1)

    model = FixedModel()
    session = ChatSession(model, tokenizer, 'Helpful.', context_limit=128, max_new_tokens=32,
                          repetition_penalty=1.1, no_repeat_ngram_size=4)
    assert session.reply('Hi') == '陪你陪你陪你'
    assert model.kwargs['eos_token_id'] == tokenizer.eos_token_id
    assert model.kwargs['repetition_penalty'] == 1.1
    assert model.kwargs['no_repeat_ngram_size'] == 4
    assert model.kwargs['do_sample'] is True
    assert session.last_generation['stopped_on_eos'] is True
    assert session.last_generation['hit_token_limit'] is False
    assert session.messages[-1]['content'] == '陪你陪你陪你'


def test_diagnostics_distinguish_token_limit_from_eos(tokenizer):
    import torch

    class FixedModel:
        device = 'cpu'

        def generate(self, **kwargs):
            ids = [tokenizer.encode('a', add_special_tokens=False)[0]] * kwargs['max_new_tokens']
            return torch.cat([kwargs['input_ids'], torch.tensor([ids])], dim=1)

    session = ChatSession(FixedModel(), tokenizer, 'Helpful.', context_limit=128, max_new_tokens=4)
    session.reply('Hi')
    assert session.last_generation['generated_tokens'] == 4
    assert session.last_generation['stopped_on_eos'] is False
    assert session.last_generation['hit_token_limit'] is True


def test_repetition_detector_ignores_normal_short_reduplication():
    assert not has_degenerate_repetition('哈哈哈哈，好呀。')
    assert not has_degenerate_repetition('我陪你聊聊，今天发生了什么？')
    assert has_degenerate_repetition('陪你' * 32)
    assert has_degenerate_repetition('我陪你\n' + '陪你' * 32)
    assert has_degenerate_repetition('\n'.join(['困了'] * 6))
    assert not has_degenerate_repetition('我困了\n我困了')
    assert not has_degenerate_repetition('晚安\n好梦\n晚安\n好梦')


def test_degenerate_reply_does_not_poison_following_history(tokenizer):
    import torch

    class FixedModel:
        device = 'cpu'

        def generate(self, **kwargs):
            ids = tokenizer.encode('陪你' * 32, add_special_tokens=False) + [tokenizer.eos_token_id]
            return torch.cat([kwargs['input_ids'], torch.tensor([ids])], dim=1)

    session = ChatSession(FixedModel(), tokenizer, 'Helpful.', context_limit=256, max_new_tokens=128)
    assert session.reply('Hi') == '陪你' * 32
    assert session.last_generation['degenerate_repetition_detected'] is True
    assert session.last_generation['history_committed'] is False
    assert len(session.messages) == 1
