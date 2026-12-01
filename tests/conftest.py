import os

import pytest


@pytest.fixture
def tokenizer():
    from src.data_loader import load_tokenizer
    if not os.environ.get('TOKENIZER_PATH'):
        pytest.fail('Set TOKENIZER_PATH to verified Qwen3-4B tokenizer assets before running tests')
    return load_tokenizer({'model': {'name': 'Qwen/Qwen3-4B'}})


@pytest.fixture
def conversation():
    return {'messages': [{'role': 'system', 'content': '你是一位耐心的聊天助手。'},
                         {'role': 'user', 'content': '今天有点累。'},
                         {'role': 'assistant', 'content': '辛苦啦，想聊聊今天发生的事吗？'},
                         {'role': 'user', 'content': '工作有点多。'},
                         {'role': 'assistant', 'content': '我们慢慢聊，我在听。'}]}
