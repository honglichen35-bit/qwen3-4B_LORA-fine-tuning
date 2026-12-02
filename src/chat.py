"""Multi-turn inference with explicit LoRA/base comparison and bounded history."""
import copy
import json
import re
from contextlib import nullcontext
from pathlib import Path


def has_degenerate_repetition(text):
    """Flag long verbatim loops or four identical consecutive short lines."""
    previous, streak = None, 0
    for line in (line.strip() for line in text.splitlines() if line.strip()):
        streak = streak + 1 if line == previous else 1
        previous = line
        if len(line) >= 2 and streak >= 4:
            return True
    return any(len(match[0]) >= 32 for match in re.finditer(r'(.{1,16})\1{7,}', text))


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
    def __init__(self, model, tokenizer, system, context_limit=1024, max_new_tokens=256, greedy=False,
                 repetition_penalty=1.0, no_repeat_ngram_size=0, *, memory=None, memory_token_budget=384):
        if max_new_tokens < 1 or context_limit <= max_new_tokens:
            raise ValueError('Require 0 < max_new_tokens < context_limit')
        self.model = model
        self.tokenizer = tokenizer
        self.system = system
        self.context_limit = context_limit
        self.max_new_tokens = max_new_tokens
        self.greedy = greedy
        if repetition_penalty < 1.0 or no_repeat_ngram_size < 0:
            raise ValueError('Require repetition_penalty >= 1 and no_repeat_ngram_size >= 0')
        self.repetition_penalty = repetition_penalty
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.memory = memory
        self.memory_token_budget = memory_token_budget
        self.last_generation = None
        self.base = False
        self.reset()

    def reset(self):
        self.messages = [{'role': 'system', 'content': self.system}]

    def set_base(self, enabled):
        self.base = enabled
        self.reset()  # base comparison starts with independent conversation context

    def render(self, messages):
        return self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  enable_thinking=False, return_dict=True, return_tensors='pt')

    def prepare(self, user):
        if not user.strip():
            raise ValueError('Message is empty')
        messages = self.messages + [{'role': 'user', 'content': user}]
        removed = 0
        while True:
            inputs = self.render(messages)
            if inputs['input_ids'].shape[-1] + self.max_new_tokens <= self.context_limit:
                return messages, inputs, removed
            if len(messages) <= 2:
                raise ValueError('System prompt/current input exceeds context budget; shorten it or raise --context-limit')
            messages = [messages[0]] + messages[3:]  # drop oldest complete user/assistant pair
            removed += 1

    def add_memory(self, messages, inputs, user, force):
        from .rag import GROUNDING, MEMORY_QUESTION

        if not (force or MEMORY_QUESTION.search(user)):
            return inputs, {'queried': False, 'sources': []}
        hits = self.memory.search(user)
        metadata = {'queried': True, 'retrieved': len(hits), 'sources': []}
        budget = min(self.memory_token_budget,
                     self.context_limit - self.max_new_tokens - inputs['input_ids'].shape[-1])
        base_length = inputs['input_ids'].shape[-1]
        system = messages[0]['content'] + '\n\n' + GROUNDING + '\n历史记录 JSON：\n'

        def render(evidence):
            prompt = system + ('\n'.join(evidence) if evidence else '[]')
            encoded = self.render([{'role': 'system', 'content': prompt}, *messages[1:]])
            if encoded['input_ids'].shape[-1] - base_length <= budget:
                return encoded
            return None

        augmented = render([])
        if augmented is None:
            raise ValueError('No room for RAG instructions. Shorten the question, use /reset or raise --context-limit.')
        evidence = []
        for hit in hits:
            number = len(evidence) + 1
            # Preserve each original excerpt. Try fewer complete excerpts if the chunk is too long.
            for size in range(len(hit.excerpts), 0, -1):
                excerpts = hit.excerpts[:size]
                entry = hit.evidence(number, excerpts, include_heading=False)
                candidate = render([*evidence, entry])
                if candidate is None:
                    continue
                if hit.candidate_header:
                    with_header = hit.evidence(number, excerpts)
                    header_candidate = render([*evidence, with_header])
                    if header_candidate is not None:
                        entry, candidate = with_header, header_candidate
                augmented = candidate
                evidence.append(entry)
                metadata['sources'].append({'citation': f'M{number}', 'kind': hit.kind,
                                            'event_id': hit.event_id, 'score': round(hit.score, 4),
                                            'message_ids': list(dict.fromkeys(item['message_id'] for item in excerpts))})
                break
        return augmented, metadata

    def reply(self, user, streamer=None, notice=None, *, force_memory=False):
        import torch
        messages, inputs, removed = self.prepare(user)
        if removed and notice:
            notice(removed)
        memory = None
        if self.memory is not None:
            inputs, memory = self.add_memory(messages, inputs, user, force_memory)
            if memory['queried'] and not memory['sources']:
                self.last_generation = {'mode': 'base' if self.base else 'lora', 'generated_tokens': 0,
                                        'degenerate_repetition_detected': False, 'history_committed': False,
                                        'memory': memory}
                return '这次没找到足够的聊天记录。你可以换个关键词，或者补充一个时间或话题。'
        inputs = inputs.to(self.model.device)
        kwargs = dict(max_new_tokens=self.max_new_tokens, do_sample=not self.greedy, use_cache=True,
                      pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.tokenizer.eos_token_id,
                      repetition_penalty=self.repetition_penalty, no_repeat_ngram_size=self.no_repeat_ngram_size)
        if not self.greedy:
            kwargs.update(temperature=0.7, top_p=0.8, top_k=20)
        if streamer is not None:
            kwargs['streamer'] = streamer
        adapter_mode = self.model.disable_adapter() if self.base else nullcontext()
        with torch.inference_mode(), adapter_mode:
            output = self.model.generate(**inputs, **kwargs)
        generated = output[0, inputs['input_ids'].shape[-1]:]
        tokens = generated.tolist()
        self.last_generation = {'mode': 'base' if self.base else 'lora', 'generated_tokens': len(tokens),
                                'eos_token_id': self.tokenizer.eos_token_id,
                                'last_token_id': tokens[-1] if tokens else None,
                                'stopped_on_eos': bool(tokens and tokens[-1] == self.tokenizer.eos_token_id),
                                'hit_token_limit': len(tokens) >= self.max_new_tokens,
                                'repetition_penalty': self.repetition_penalty,
                                'no_repeat_ngram_size': self.no_repeat_ngram_size}
        answer = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        repeated = has_degenerate_repetition(answer)
        self.last_generation['degenerate_repetition_detected'] = repeated
        self.last_generation['history_committed'] = not repeated
        if memory is not None:
            self.last_generation['memory'] = memory
        # Do not feed a long generated loop back into the next model prompt.
        if not repeated:
            self.messages = messages + [{'role': 'assistant', 'content': answer}]
        return answer
