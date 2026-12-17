import json

import pytest

from src.data_loader import encode_record, read_jsonl
from src.distillation import encoded_split, mix, prepare_sources, prompt_pool, rejection


def test_only_split_complete_turns(conversation, tokenizer):
    messages = conversation['messages']
    size = len(encode_record(conversation, tokenizer)[0]['labels'])
    pieces = list(encoded_split([conversation], tokenizer, size - 1))
    assert len(pieces) == 2
    assert [m for row, _ in pieces for m in row['messages'][1:]] == messages[1:]
    with pytest.raises(ValueError, match='Single turn'):
        list(encoded_split([conversation], tokenizer, 5))


@pytest.mark.parametrize('answer', ['我们上次去过海南', '我刚给你煮了汤', '陪你陪你陪你', '<think>推理</think>'])
def test_candidate_filter(answer):
    assert rejection(answer)


def test_private_mixture_and_holdout(tmp_path, tokenizer, conversation):
    data = {'real_fraction': 0.2}
    for key, content in [('train_file', json.dumps(conversation)), ('persona', '你是虚拟男友'),
                         ('validation_file', json.dumps(conversation)),
                         ('prompts', '现在可以聊聊吗\n现在可以聊聊吗？\n明天有空吗')]:
        data[key] = tmp_path / key
        data[key].write_text(content, encoding='utf-8')
    config = {'data': data, 'seed': 42}
    with pytest.raises(ValueError, match='overlap'):
        prepare_sources(config)
    validation = {'messages': conversation['messages'][:3]}
    validation['messages'][1]['content'] = '明天有空吗？'
    data['validation_file'].write_text(json.dumps(validation), encoding='utf-8')
    system, train, valid, held_out = prepare_sources(config)
    questions = prompt_pool(config, train, held_out)
    assert questions.count('现在可以聊聊吗') == 1
    assert '明天有空吗' not in questions
    candidates = [{'question': f'今天怎么样{i}', 'answer': f'你说第{i}件事呀', 'complete': True}
                  for i in range(4)]
    candidates += [candidates[0], dict(candidates[1], complete=False), dict(candidates[2], question='明天有空吗')]
    destination = tmp_path / 'student'
    report = mix(config, train, valid, system, held_out, candidates, tokenizer, 1024, destination)
    assert report['rejected'] == {'held_out': 1, 'incomplete': 1, 'duplicate': 1}
    assert report['real'] == 1 and report['synthetic'] == 4
    assert len(read_jsonl(destination / 'train.jsonl')) == 5
    assert read_jsonl(destination / 'validation.jsonl') == valid
    with pytest.raises(FileExistsError):
        mix(config, train, valid, system, held_out, candidates, tokenizer, 1024, destination)
