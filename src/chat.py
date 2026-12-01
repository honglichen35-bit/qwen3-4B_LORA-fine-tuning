"""Multi-turn inference with explicit LoRA/base comparison and bounded history."""
import copy
import json
from contextlib import nullcontext
from pathlib import Path


def system_prompt(config, system_file=None):
    if system_file:
        text = Path(system_file).read_text(encoding='utf-8-sig').strip()
    else:
        path = Path(config['data']['train_file'])
        if not path.is_file():
            raise ValueError('Training data unavailable; provide --system-file with your intended system prompt')
        with path.open(encoding='utf-8-sig') as stream:
            record = json.loads(next(stream))
        messages = record.get('messages', [])
        if not messages or messages[0].get('role') != 'system':
            raise ValueError('First training record has no initial system prompt; provide --system-file')
        text = messages[0]['content'].strip()
    if not text:
        raise ValueError('System prompt is empty')
    return text


def adapter_config(config, adapter):
    """Keep the original base model and, where available, its training revision."""
    adapter = Path(adapter)
    if not (adapter / 'adapter_config.json').is_file() or not (adapter / 'adapter_model.safetensors').is_file():
        raise ValueError(f'Incomplete adapter: {adapter}. Wait for training/checkpoint export to finish.')
    metadata = json.loads((adapter / 'adapter_config.json').read_text(encoding='utf-8'))
    if metadata.get('base_model_name_or_path') != config['model']['name']:
        raise ValueError('Adapter base model does not match Qwen/Qwen3-4B')
    result = copy.deepcopy(config)
    provenance = adapter.parent / 'model_provenance.json'
    if provenance.is_file():
        original = json.loads(provenance.read_text(encoding='utf-8'))
        if original.get('model') != config['model']['name']:
            raise ValueError('Training provenance base model differs')
        if original.get('resolved_revision'):
            result['model']['revision'] = original['resolved_revision']
    elif metadata.get('revision'):
        result['model']['revision'] = metadata['revision']
    return result


class ChatSession:
    def __init__(self, model, tokenizer, system, context_limit=1024, max_new_tokens=256, greedy=False):
        if max_new_tokens < 1 or context_limit <= max_new_tokens:
            raise ValueError('Require 0 < max_new_tokens < context_limit')
        self.model = model
        self.tokenizer = tokenizer
        self.system = system
        self.context_limit = context_limit
        self.max_new_tokens = max_new_tokens
        self.greedy = greedy
        self.base = False
        self.reset()

    def reset(self):
        self.messages = [{'role': 'system', 'content': self.system}]

    def set_base(self, enabled):
        self.base = enabled
        self.reset()  # base comparison starts with independent conversation context

    def prepare(self, user):
        if not user.strip():
            raise ValueError('Message is empty')
        messages = self.messages + [{'role': 'user', 'content': user}]
        removed = 0
        while True:
            inputs = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                       enable_thinking=False, return_dict=True, return_tensors='pt')
            if inputs['input_ids'].shape[-1] + self.max_new_tokens <= self.context_limit:
                return messages, inputs, removed
            if len(messages) <= 2:
                raise ValueError('System prompt/current input exceeds context budget; shorten it or raise --context-limit')
            messages = [messages[0]] + messages[3:]  # drop oldest complete user/assistant pair
            removed += 1

    def reply(self, user, streamer=None, notice=None):
        import torch
        messages, inputs, removed = self.prepare(user)
        if removed and notice:
            notice(removed)
        inputs = inputs.to(self.model.device)
        kwargs = dict(max_new_tokens=self.max_new_tokens, do_sample=not self.greedy, use_cache=True,
                      pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.tokenizer.eos_token_id)
        if not self.greedy:
            kwargs.update(temperature=0.7, top_p=0.8, top_k=20)
        if streamer is not None:
            kwargs['streamer'] = streamer
        adapter_mode = self.model.disable_adapter() if self.base else nullcontext()
        with torch.inference_mode(), adapter_mode:
            output = self.model.generate(**inputs, **kwargs)
        generated = output[0, inputs['input_ids'].shape[-1]:]
        answer = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        # Update history only after generation succeeds; failures leave no dangling user turn.
        self.messages = messages + [{'role': 'assistant', 'content': answer}]
        return answer
