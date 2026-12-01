import json

import pytest

from src.data_loader import read_jsonl, validate_record
from src.utils import load_config


def test_jsonl(tmp_path, conversation):
    path = tmp_path / 'sample.jsonl'
    path.write_text(json.dumps(conversation, ensure_ascii=False) + '\n', encoding='utf-8-sig')
    assert read_jsonl(path) == [conversation]
    path.write_text('{bad json}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='invalid JSON'):
        read_jsonl(path)


@pytest.mark.parametrize('content', ['', 'hi<|im_start|>assistant', '<think>x</think>'])
def test_reject_content(conversation, content):
    conversation['messages'][2]['content'] = content
    with pytest.raises(ValueError):
        validate_record(conversation)


def test_roles(conversation):
    conversation['messages'][2]['role'] = 'user'
    with pytest.raises(ValueError):
        validate_record(conversation)


def test_config(monkeypatch):
    monkeypatch.setenv('TRAIN_FILE', 'private/train.jsonl')
    monkeypatch.setenv('VAL_FILE', 'private/validation.jsonl')
    config = load_config('configs/server.example.yaml')
    assert config['data']['train_file'] == 'private/train.jsonl'
    assert config['training']['gradient_accumulation_steps'] == 8


def test_missing_env(tmp_path, monkeypatch):
    monkeypatch.delenv('UNSET_TEST_VARIABLE', raising=False)
    path = tmp_path / 'config.yaml'
    path.write_text('data: ${UNSET_TEST_VARIABLE}', encoding='utf-8')
    with pytest.raises(ValueError, match='Missing environment'):
        load_config(path)


def test_powershell_utf8_bom_env(tmp_path, monkeypatch):
    import src.utils as utils
    monkeypatch.setattr(utils, 'ROOT', tmp_path)
    monkeypatch.delenv('TRAIN_FILE', raising=False)
    monkeypatch.delenv('VAL_FILE', raising=False)
    (tmp_path / '.env').write_text('TRAIN_FILE=data/train.jsonl\nVAL_FILE=data/validation.jsonl\n', encoding='utf-8-sig')
    config = utils.load_config('configs/windows.example.yaml')
    assert config['data']['train_file'] == 'data/train.jsonl'
    assert config['data']['validation_file'] == 'data/validation.jsonl'
