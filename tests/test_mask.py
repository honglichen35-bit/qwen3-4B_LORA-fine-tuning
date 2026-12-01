import pytest

from src.data_loader import AssistantCollator, encode_record


def test_all_assistants_only(tokenizer, conversation):
    encoded, counts = encode_record(conversation, tokenizer)
    assert len(counts) == 2
    supervised = tokenizer.decode([t for t in encoded['labels'] if t != -100])
    assert supervised == '辛苦啦，想聊聊今天发生的事吗？<|im_end|>我们慢慢聊，我在听。<|im_end|>'
    assert encoded['input_ids'] == tokenizer.apply_chat_template(conversation['messages'], tokenize=True, enable_thinking=False)
    assert encoded['labels'][0] == -100


def test_no_truncation(tokenizer, conversation):
    with pytest.raises(ValueError, match='exceeds'):
        encode_record(conversation, tokenizer, 10)


def test_collator(tokenizer, conversation):
    pytest.importorskip('torch')
    long = encode_record(conversation, tokenizer)[0]
    short = encode_record({'messages': conversation['messages'][:3]}, tokenizer)[0]
    batch = AssistantCollator(tokenizer)([long, short])
    length = len(short['input_ids'])
    assert (batch['labels'][1, length:] == -100).all()
    assert (batch['attention_mask'][1, length:] == 0).all()
    assert batch['labels'][0].tolist() == long['labels']


@pytest.mark.parametrize('content', ['\n\n你好！', '你好🙂\n第二行', ' leading and trailing ', '重复重复重复'])
def test_unicode_and_whitespace(tokenizer, conversation, content):
    conversation['messages'][-1]['content'] = content
    _, counts = encode_record(conversation, tokenizer)
    assert min(counts) > 0
