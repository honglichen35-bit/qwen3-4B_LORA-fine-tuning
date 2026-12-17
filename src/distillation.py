"""Local, text-only response distillation. Never feed validation prompts to the teacher generator."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import tempfile

from .chat import has_degenerate_repetition
from .data_loader import CONTROL, encode_record, read_jsonl, validate_record
from .utils import file_hash


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def normalized(text):
    return re.sub(r'[\W_]+', '', text.casefold()) or text.strip()


def rejection(text):
    if not text.strip() or CONTROL.search(text) or re.search(r'撤回了一条消息|^\[(图片|语音|视频)\]$', text):
        return 'control_or_empty'
    if has_degenerate_repetition(text) or re.search(r'(.{2,20})\1{2,}', normalized(text)):
        return 'repeat'
    if re.search(r'我(?:刚刚?|已经|马上|这就|一会儿|现在|明天|会)?(?:就|在|去|来)?(?:给你|帮你|替你)?'
                 r'(?:煮|做饭|做了|买了|去接你|接你|在楼下等你|到你家|开车|出门了)|'
                 r'我们(?:以前|上次|那次|去年|一起)?(?:去过|去了|一起去过)', text):
        return 'possible_invented_action'
    return None


def prepare_sources(config):
    data = config['data']
    persona = Path(data['persona']).read_text(encoding='utf-8-sig').strip()
    system = {'role': 'system', 'content': persona}

    def read_split(key):
        records = []
        for record in read_jsonl(data[key]):
            turns = [{'role': m['role'], 'content': m['content'].strip()} for m in record['messages'][1:]]
            records.append(validate_record({'messages': [system, *turns]}))
        return records

    train = read_split('train_file')
    validation = read_split('validation_file')
    held_out = {fingerprint(row) for row in validation}
    if any(fingerprint(row) in held_out for row in train):
        raise ValueError('Train/validation overlap after persona normalization')
    questions = {normalized(m['content']) for row in validation for m in row['messages'] if m['role'] == 'user'}
    blocked = Counter()
    clean = []
    seen = set()
    for row in train:
        key = fingerprint(row)
        reason = next((reason for m in row['messages'] if m['role'] == 'assistant'
                       and (reason := rejection(m['content']))), None)
        if reason or key in seen:
            blocked[reason or 'duplicate'] += 1
            continue
        clean.append(row)
        seen.add(key)
    if not clean:
        raise ValueError('No usable real training examples')
    print('Real training records:', len(clean), 'validation:', len(validation), 'excluded:', dict(blocked))
    return system, clean, validation, questions


def prompt_pool(config, train, held_out):
    extra = Path(config['data']['prompts']).read_text(encoding='utf-8-sig').splitlines()
    # Prefer opening questions so a small pilot does not depend on omitted conversation history.
    questions = [row['messages'][1]['content'] for row in train]
    follow_ups = [m['content'] for row in train for m in row['messages'][3::2]]
    rng = random.Random(config['seed'])
    rng.shuffle(questions)
    rng.shuffle(follow_ups)
    seen = set(held_out)
    result = []
    for question in extra + questions + follow_ups:
        question = question.strip()
        key = normalized(question)
        if len(key) < 3 or key in seen or rejection(question):
            continue
        seen.add(key)
        result.append(question)
    if not result:
        raise ValueError('No eligible prompts. Supply additional questions in data.prompts')
    return result


def encoded_split(rows, tokenizer, limit):
    """Split long conversations only between complete turns, never truncate a label."""
    for row in rows:
        encoded, _ = encode_record(row, tokenizer)
        if len(encoded['input_ids']) <= limit:
            yield row, encoded
            continue
        messages = row['messages']
        if len(messages) == 3:
            raise ValueError(f'Single turn exceeds {limit} tokens, review data or increase max_length')
        middle = 1 + 2 * (len(messages) // 4)
        pieces = [{'messages': messages[:middle]}, {'messages': [messages[0], *messages[middle:]]}]
        yield from encoded_split(pieces, tokenizer, limit)


def source_identity(config):
    data = config['data']
    return {key: file_hash(data[key]) for key in ('train_file', 'validation_file', 'persona')}


def mix(config, train, validation, system, held_out, candidates, tokenizer, limit, destination):
    if destination.exists():
        raise FileExistsError(f'Choose a new student dataset directory: {destination}')
    real = [row for row, _ in encoded_split(train, tokenizer, limit)]
    valid = [row for row, _ in encoded_split(validation, tokenizer, limit)]
    validation_keys = {fingerprint(row) for row in valid}
    real = [row for row in real if fingerprint(row) not in validation_keys]
    known = {fingerprint(row) for row in real} | validation_keys
    questions, answers, synthetic = set(), set(), []
    counts = Counter()
    for item in candidates:
        question, answer = item['question'], item['answer']
        reason = rejection(answer)
        if not item['complete']:
            reason = 'incomplete'
        if normalized(question) in held_out:
            reason = 'held_out'
        if reason:
            counts[reason] += 1
            continue
        row = validate_record({'messages': [system, {'role': 'user', 'content': question},
                                            {'role': 'assistant', 'content': answer}]})
        if fingerprint(row) in known or normalized(question) in questions or normalized(answer) in answers:
            counts['duplicate'] += 1
            continue
        if len(encode_record(row, tokenizer)[0]['input_ids']) > limit:
            counts['overlength'] += 1
            continue
        synthetic.append(row)
        questions.add(normalized(question))
        answers.add(normalized(answer))
    if not synthetic or not real:
        raise ValueError(f'Need real and accepted synthetic examples. Rejections: {dict(counts)}')
    rng = random.Random(config['seed'])
    fraction = config['data']['real_fraction']
    if not 0 < fraction < 1:
        raise ValueError('real_fraction must be between zero and one')
    required = max(1, round(len(synthetic) * fraction / (1 - fraction)))
    repeats, remainder = divmod(required, len(real))
    mixed = synthetic + real * repeats + rng.sample(real, remainder)
    rng.shuffle(mixed)
    report = {'real': required, 'synthetic': len(synthetic), 'validation': len(valid),
              'rejected': dict(counts), 'sources': source_identity(config), 'seed': config['seed']}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp) / 'student'
        staging.mkdir()
        for name, rows in [('train', mixed), ('validation', valid)]:
            with (staging / f'{name}.jsonl').open('w', encoding='utf-8') as stream:
                for row in rows:
                    print(json.dumps(row, ensure_ascii=False), file=stream)
        (staging / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        staging.rename(destination)
    return report
