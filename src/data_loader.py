"""Official template rendering and fail-closed, explicit assistant labels."""
import json
import re
from pathlib import Path

CONTROL = re.compile(r'<\|[^>]+\|>|</?think>|</?tool_call>|</?tool_response>')
HEADER = re.compile(r'<\|im_start\|>(system|user|assistant)\n')
EMPTY_THINK = '<think>\n\n</think>\n\n'


def validate_record(record, location='sample'):
    messages = record.get('messages') if isinstance(record, dict) else None
    if not isinstance(messages, list) or len(messages) < 3:
        raise ValueError(f'{location}: messages must contain system/user/assistant')
    if not isinstance(messages[0], dict) or not isinstance(messages[-1], dict):
        raise ValueError(f'{location}: messages must be objects')
    if messages[0].get('role') != 'system' or messages[-1].get('role') != 'assistant':
        raise ValueError(f'{location}: require initial system and final assistant')
    for index, message in enumerate(messages):
        role = 'system' if index == 0 else ('user' if index % 2 else 'assistant')
        if not isinstance(message, dict) or message.get('role') != role:
            raise ValueError(f'{location}: invalid role sequence at message {index}')
        content = message.get('content')
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f'{location}: empty/non-string content at message {index}')
        if CONTROL.search(content) or message.get('tool_calls') or message.get('reasoning_content'):
            raise ValueError(f'{location}: control tokens/tools/reasoning are unsupported')
    return {'messages': messages}


def read_jsonl(path):
    records = []
    with Path(path).open(encoding='utf-8-sig') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f'{Path(path).name}:{line_number}: blank record')
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{Path(path).name}:{line_number}: invalid JSON') from exc
            records.append(validate_record(record, f'{Path(path).name}:{line_number}'))
    if not records:
        raise ValueError(f'{Path(path).name}: empty dataset')
    return records


def load_tokenizer(config):
    import os
    from transformers import AutoTokenizer
    source = os.environ.get('TOKENIZER_PATH', config['model']['name'])
    tokenizer = AutoTokenizer.from_pretrained(
        source, revision=config['model'].get('revision', 'main'), trust_remote_code=False,
        use_fast=True,
    )
    if not tokenizer.is_fast or not tokenizer.chat_template:
        raise ValueError('Fast tokenizer and official chat template required')
    tokenizer.padding_side = 'right'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def encode_record(record, tokenizer, max_length=None):
    messages = validate_record(record)['messages']
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    headers = list(HEADER.finditer(text))
    if len(headers) != len(messages):
        raise ValueError('Template message boundaries differ from input')
    spans = []
    for index, (message, header) in enumerate(zip(messages, headers)):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        segment = text[header.end():end]
        if header[1] != message['role'] or not segment.endswith('<|im_end|>\n'):
            raise ValueError('Unexpected official template structure')
        body = segment[:-len('<|im_end|>\n')]
        content = message['content']
        scaffold = EMPTY_THINK if message['role'] == 'assistant' and body.startswith(EMPTY_THINK) else ''
        expected = content.lstrip('\n') if scaffold else content
        if body != scaffold + expected:
            raise ValueError('Template changed message content; mask must be reviewed')
        if message['role'] == 'assistant':
            spans.append((header.end() + len(scaffold), end - 1))  # response + EOS, excluding newline
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    ids, offsets = encoded['input_ids'], encoded['offset_mapping']
    official_ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                                 add_generation_prompt=False, enable_thinking=False)
    if ids != official_ids:
        raise ValueError('Token IDs differ from official chat template')
    if max_length and len(ids) > max_length:
        raise ValueError(f'Sequence has {len(ids)} tokens, exceeds {max_length}; adjust max_length explicitly')
    labels = [-100] * len(ids)
    counts = []
    for start, end in spans:
        positions = []
        for i, (left, right) in enumerate(offsets):
            if right > start and left < end:
                if left < start or right > end or left == right:
                    raise ValueError('Token crosses assistant boundary')
                labels[i] = ids[i]
                positions.append(i)
        if not positions or tokenizer.decode([ids[i] for i in positions]) != text[start:end]:
            raise ValueError('Assistant span does not decode exactly, refusing training')
        counts.append(len(positions))
    if labels[0] != -100 or not counts:
        raise ValueError('Invalid causal labels')
    return {'input_ids': ids, 'attention_mask': [1] * len(ids), 'labels': labels}, counts


class AssistantCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        import torch
        length = max(len(f['input_ids']) for f in features)
        result = {key: [] for key in ('input_ids', 'attention_mask', 'labels')}
        for feature in features:
            for key, pad in [('input_ids', self.tokenizer.pad_token_id), ('attention_mask', 0), ('labels', -100)]:
                result[key].append(feature[key] + [pad] * (length - len(feature[key])))
        return {key: torch.tensor(value, dtype=torch.long) for key, value in result.items()}


def prepare_data(config, tokenizer):
    from datasets import Dataset
    result = []
    for key in ('train_file', 'validation_file'):
        records = read_jsonl(config['data'][key])
        result.append(Dataset.from_list([encode_record(r, tokenizer, config['training']['max_length'])[0] for r in records]))
    return result
