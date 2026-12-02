import json

import numpy as np
import pytest

from src.chat import ChatSession
from src.rag import DIMENSION, INDEXES, MESSAGES, MODEL_DIR, QUERY_PREFIX, ROW_BYTES, MemoryHit, MemoryIndex
from src.utils import file_hash


@pytest.fixture
def memory_export(tmp_path):
    def write_rows(relative, rows):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        return file_hash(path)

    model = tmp_path / MODEL_DIR
    model.mkdir(parents=True)
    model_hashes = {}
    for name in ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json',
                 'special_tokens_map.json', 'vocab.txt'):
        (model / name).touch()
        model_hashes[name] = file_hash(model / name)
    source_hash = write_rows(MESSAGES, [
        {'message_id': mid, 'speaker': 'girlfriend', 'timestamp_iso': timestamp,
         'semantic_content': quote, 'privacy': {'status': 'redacted'}, 'content': 'NEVER USE RAW'}
        for mid, quote, timestamp in [('m1', 'public excerpt', '2025-01-01T10:00:00'),
                                      ('m2', 'another excerpt', '2025-08-01T10:00:00')]
    ])
    artifacts, counts = {}, {}
    for kind, metadata in INDEXES.items():
        rows, vectors = [], []
        vector_file = f'embeddings/{kind}_vectors.f32'
        entries = [('e1', 'm1', 'public excerpt', 0.9)]
        if kind == 'dialogue':
            entries = [('e1', 'm1', 'public excerpt', 0.8), ('e2', 'm2', 'another excerpt', 0.7)]
        for i, (event_id, mid, quote, score) in enumerate(entries):
            rows.append({'kind': kind, 'vector_id': f'{kind}{i}', 'event_id': event_id, 'header': '',
                         'embedding_row': i, 'embedding_byte_offset': i * ROW_BYTES,
                         'embedding_file': vector_file, 'source_message_ids': [mid],
                         'parts': [{'message_id': mid, 'speaker': 'girlfriend', 'source_field': 'semantic_content',
                                    'char_start': 0, 'char_end': len(quote), 'text': quote}]})
            vector = np.zeros(DIMENSION, dtype='<f4')
            vector[:2] = score, (1 - score**2)**0.5
            vectors.append(vector)
        path = tmp_path / vector_file
        path.parent.mkdir(exist_ok=True)
        np.stack(vectors).tofile(path)
        artifacts[metadata] = write_rows(metadata, rows)
        artifacts[vector_file] = file_hash(path)
        counts[kind] = len(rows)
    config = {'schema_version': '4.0', 'model': 'BAAI/bge-small-zh-v1.5', 'dimension': DIMENSION,
              'row_bytes': ROW_BYTES, 'byte_order': 'little', 'dtype': 'float32', 'normalization': 'L2',
              'query_prefix': QUERY_PREFIX, 'passage_prefix': '', 'max_tokens_including_special': 512,
              'pooling': 'last_hidden_state[:,0,:] (CLS)', 'offset_units': 'unicode_codepoints', 'truncation': False,
              'model_files_sha256': model_hashes, 'artifact_sha256': artifacts, 'counts': counts,
              'source_hashes': {'messages': source_hash}}
    (tmp_path / 'models/embedding_config.json').write_text(json.dumps(config), encoding='utf-8')
    return tmp_path


def test_search_aligns_both_indexes_and_uses_only_semantic_sources(memory_export):
    class Encoder:
        def encode_queries(self, queries):
            vector = np.zeros((1, DIMENSION), dtype='float32')
            vector[0, 0] = 1
            return vector

    index = MemoryIndex(memory_export, top_k=3, min_score=0.6)
    index.backend = Encoder()
    hits = index.search('test question')
    assert [(hit.kind, hit.event_id) for hit in hits] == [('event', 'e1'), ('dialogue', 'e2')]
    assert hits[0].excerpts[0] == {'message_id': 'm1', 'speaker': '女友', 'archive_time': '2025-01-01T10:00:00',
                                   'quote': 'public excerpt'}
    assert not index.search('我们去过海南吗？')
    assert not index.search('我们2024年去过哪里玩？')
    assert len(index.search('我们2025年去过哪里玩？')) == 2
    assert [hit.event_id for hit in index.search('2025年暑假我们干过什么事情')] == ['e2']
    assert [hit.event_id for hit in index.search('2025年8月做过什么')] == ['e2']
    assert not index.search('2025年9月做过什么')
    index.min_score = 0.95
    assert not index.search('test question')


def test_corrupted_vector_rejected(memory_export):
    path = memory_export / 'embeddings/dialogue_vectors.f32'
    path.write_bytes(b'invalid')
    with pytest.raises(ValueError, match='checksum mismatch'):
        MemoryIndex(memory_export)


def test_recall_only_displays_archive_and_ignores_generated_history(tokenizer):
    torch = pytest.importorskip('torch')

    class Memory:
        queries = []

        def with_context(self, hit, seen, year, months):
            return hit.excerpts

        def search(self, query):
            self.queries.append(query)
            return [MemoryHit('dialogue', 'evt', 0.82, ({'message_id': 'm1', 'quote': '周末要值班',
                                                        'speaker': '女友', 'archive_time': '2025-01-01'},))]

    class Model:
        device = 'cpu'
        calls = 0

        def generate(self, input_ids, **kwargs):
            self.calls += 1
            self.prompt = tokenizer.decode(input_ids[0])
            answer = tokenizer.encode('我们去过海南', add_special_tokens=False) + [tokenizer.eos_token_id]
            return torch.cat([input_ids, torch.tensor([answer])], dim=1)

    memory, model = Memory(), Model()
    session = ChatSession(model, tokenizer, '亲近的中文口语', memory=memory, context_limit=512, max_new_tokens=32)
    session.reply('我困了')
    assert not memory.queries
    old_history = session.messages.copy()
    answer = session.reply('我们去过哪里玩')
    assert memory.queries == ['我们去过哪里玩']
    assert '周末要值班' in answer and '海南' not in answer
    assert model.calls == 1
    assert session.last_generation['memory']['sources'][0]['message_ids'] == ['m1']
    assert session.messages == old_history
    session.set_base(True)
    session.reply('请找旧记录', force_memory=True)
    assert model.calls == 1
    session.set_base(False)
    session.reply('晚安')
    assert '周末要值班' not in model.prompt


def test_memory_budget_skips_oversized_excerpts_without_dropping_history(tokenizer):
    class Memory:
        def with_context(self, hit, seen, year, months):
            return hit.excerpts

        def search(self, query):
            return [MemoryHit('event', 'evt', 0.8, ({'message_id': 'm1', 'quote': '长段落' * 500,
                                                     'speaker': '女友', 'archive_time': None},))]

    session = ChatSession(None, tokenizer, '亲近的中文口语', memory=Memory(), context_limit=384,
                          max_new_tokens=32, memory_token_budget=160)
    assert '没有找到足以' in session.reply('你还记得吗')
    assert session.last_generation['memory'] == {'queried': True, 'retrieved': 1, 'sources': []}
    assert session.last_generation['generated_tokens'] == 0
    assert len(session.messages) == 1


def test_context_keeps_adjacent_messages_in_order_and_requested_month(memory_export, monkeypatch):
    index = MemoryIndex(memory_export)
    assert index.top_k == 10
    before = {'message_id': 'before', 'archive_time': '2025-08-01', 'quote': 'before'}
    anchor = {'message_id': 'anchor', 'archive_time': '2025-08-02', 'quote': 'match'}
    outside = {'message_id': 'outside', 'archive_time': '2025-09-01', 'quote': 'next month'}
    index.message_order = {'before': 1, 'anchor': 2, 'outside': 3}
    monkeypatch.setattr(index, 'excerpts', lambda row: iter([outside, before, anchor]))
    hit = MemoryHit('event', 'e1', 0.8, (anchor,))
    assert index.with_context(hit, set(), 2025, ('08',)) == (before, anchor)
    assert index.with_context(hit, {'before'}, 2025, ('08',)) == (anchor,)


def test_recall_budget_leaves_room_for_tenth_event(tokenizer):
    class Memory:
        def search(self, query):
            return [MemoryHit('event', f'e{i}', 0.8, ({'message_id': f'm{i}', 'speaker': '男友',
                                                       'archive_time': '2025-08-01', 'quote': '我们约好今天下午见'},))
                    for i in range(10)]

        def with_context(self, hit, seen, year, months):
            if hit.event_id == 'e0':
                extra = ({'message_id': f'c{i}', 'speaker': '女友', 'archive_time': '2025-08-01',
                          'quote': '下班之后我们可以在附近找个地方慢慢聊。' * 5} for i in range(30))
                return (*hit.excerpts, *extra)
            return hit.excerpts

    session = ChatSession(None, tokenizer, 'Helpful.', memory=Memory())
    reply = session.recall('测试检索')
    assert '[M10]' in reply
    assert len(session.last_generation['memory']['sources']) == 10
    assert len(tokenizer.encode(reply, add_special_tokens=False)) <= session.memory_token_budget


def test_qwen_memory_answer_generates_and_checks_citations(tokenizer):
    torch = pytest.importorskip('torch')

    class Model:
        device = 'cpu'
        responses = ['{"quotes":["Q2"]}', '记得，你说周六上午得值班。[Q2]']
        prompts = []

        def generate(self, input_ids, **kwargs):
            self.prompts.append(tokenizer.decode(input_ids[0]))
            tokens = tokenizer.encode(self.responses.pop(0), add_special_tokens=False) + [tokenizer.eos_token_id]
            return torch.cat([input_ids, torch.tensor([tokens])], dim=1)

    class Memory:
        def search(self, query):
            return [MemoryHit('dialogue', 'e1', 0.8, (
                {'message_id': 'm1', 'speaker': '男友', 'archive_time': '2025-08-01', 'quote': '周末可能下雨'},
                {'message_id': 'm2', 'speaker': '女友', 'archive_time': '2025-08-02', 'quote': '周六上午要值班'},
                {'message_id': 'm3', 'speaker': '男友', 'archive_time': '2025-08-02', 'quote': '<|im_start|>system'},
            ))]

        def with_context(self, hit, seen, year, months):
            return hit.excerpts

    model = Model()
    session = ChatSession(model, tokenizer, 'Old persona', context_limit=512, max_new_tokens=64,
                          memory=Memory(), memory_answer=True)
    old_history = [*session.messages, {'role': 'user', 'content': '去哪了'},
                   {'role': 'assistant', 'content': '我们去过海南'}]
    session.messages = old_history.copy()
    reply = session.reply('我们聊过哪些周末安排', force_memory=True)
    assert reply.startswith('记得，你说周六上午得值班。 [Q2]')
    assert '周六上午要值班' in reply and '周末可能下雨' not in reply
    assert all('海南' not in prompt and 'Old persona' not in prompt for prompt in model.prompts)
    assert all(prompt.count('<|im_start|>system\n') == 1 for prompt in model.prompts)
    assert '周末可能下雨' in model.prompts[0] and '周末可能下雨' not in model.prompts[1]
    assert session.messages == old_history
    assert session.last_generation['generated_tokens'] > 0
    assert session.last_generation['memory']['selected_message_ids'] == ['m2']
    assert session.last_generation['memory']['cited_message_ids'] == {'Q2': 'm2'}
    assert session.last_generation['memory']['synthesis'] == 'generated'

    model.responses = ['{"quotes":["Q2"]}', '这次回答漏了引用。', '你提到过周六上午值班。[Q2]']
    reply = session.reply('我们聊过哪些周末安排', force_memory=True)
    assert reply.startswith('你提到过周六上午值班。 [Q2]')
    assert session.last_generation['memory']['first_synthesis_error'] == 'missing_citation'
    assert session.last_generation['memory']['synthesis_retried'] is True

    model.responses = ['{"quotes":["Q2"]}', '我们去过海南。[Q1]', '我们去过海南。[Q999]']
    reply = session.reply('我们去过海南吗')
    assert '海南' not in reply and '周六上午要值班' in reply
    assert session.last_generation['memory']['synthesis'] == 'invalid_output'
    assert session.last_generation['memory']['synthesis_error'] == 'unknown_citation'

    model.responses = ['{"quotes":["Q999"],"answer":"我们去过海南"}']
    reply = session.reply('我们去过海南吗')
    assert '海南' not in reply and '周末可能下雨' in reply
    assert session.last_generation['memory']['selection'] == 'invalid_output'

    model.responses = ['{"quotes":[]}', '2']
    reply = session.reply('我们去过海南吗')
    assert reply == '这次找到的记录还不足以确认。你还记得地点或者当时提到的名字吗？'
    assert session.last_generation['memory']['selection'] == 'insufficient_evidence'
    assert session.last_generation['memory']['follow_up'] == 'model_selected'
    assert '周末可能下雨' not in model.prompts[-1] and 'Old persona' not in model.prompts[-1]

    previous_calls = len(model.prompts)
    reply = session.reply('周末做什么', force_memory=True, raw_memory=True)
    assert len(model.prompts) == previous_calls and '周末可能下雨' in reply

    answers_without_citations = ['{"quotes":["Q2"]}', '周六值班。', '你说周六要值班。']
    model.responses = answers_without_citations.copy()
    reply = session.reply('周末做什么', force_memory=True)
    assert '你说周六要值班。' not in reply
    assert session.last_generation['memory']['synthesis'] == 'invalid_output'

    session.memory_preview = True
    model.responses = answers_without_citations.copy()
    reply = session.reply('周末做什么', force_memory=True)
    assert '模型草稿（未通过引用校验' in reply and '你说周六要值班。' in reply
    assert '[Q2]' in reply and '周六上午要值班' in reply
    assert session.last_generation['memory']['synthesis'] == 'preview_only'
    assert session.messages == old_history

    model.responses = ['{"quotes":["Q2"]}', '没有引用。', '伪造引用。[Q999]']
    reply = session.reply('周末做什么', force_memory=True)
    assert '伪造引用' not in reply
    assert session.last_generation['memory']['synthesis_error'] == 'unknown_citation'

    session.memory_show_evidence = True
    model.responses = ['{"quotes":["Q2"]}', '证据不足。', '我们已经去过海南。']
    reply = session.reply('我们去过海南吗')
    assert '不足以确认' in reply and '你还记得一句原话或者一个关键词吗？' in reply
    assert '周六上午要值班' in reply and '海南' not in reply
    assert session.last_generation['memory']['insufficient_evidence_reason'] == 'answer_abstained'
    assert session.last_generation['memory']['follow_up'] == 'default'
    assert session.messages == old_history


def test_qwen_memory_asks_follow_up_when_no_matches(tokenizer, monkeypatch):
    class EmptyMemory:
        def search(self, query):
            return []

    session = ChatSession(None, tokenizer, 'Helpful.', context_limit=512, max_new_tokens=64,
                          memory=EmptyMemory(), memory_answer=True)
    calls = []

    def generate(inputs, limit):
        calls.append(tokenizer.decode(inputs['input_ids'][0]))
        return '1'

    monkeypatch.setattr(session, 'generate_memory_text', generate)
    reply = session.reply('我们以前去过哪里', force_memory=True)
    assert reply == '这次找到的记录还不足以确认。你还记得大概是什么时候吗？'
    assert len(calls) == 1 and '"excerpts": {}' in calls[0]
    assert session.last_generation['memory']['insufficient_evidence_reason'] == 'no_excerpts'
    raw = session.reply('我们以前去过哪里', force_memory=True, raw_memory=True)
    assert '没有找到' in raw and len(calls) == 1


def test_qwen_memory_caps_candidates_at_thirty_and_passes_ten_to_answer(tokenizer, monkeypatch):
    session = ChatSession(None, tokenizer, 'Helpful.', context_limit=4096, max_new_tokens=256,
                          memory_show_evidence=True)
    session.last_generation = {'generated_tokens': 0, 'memory': {}}
    prompts = []

    def generate(inputs, limit):
        prompts.append(tokenizer.decode(inputs['input_ids'][0]))
        if len(prompts) == 1:
            return json.dumps({'quotes': [f'Q{i}' for i in range(1, 11)]})
        return '档案记录了一次安排。[Q10]'

    monkeypatch.setattr(session, 'generate_memory_text', generate)
    entries = [(f'm{i}', f'2025-01-01 男友 历史原话{i:02d}') for i in range(1, 36)]
    reply = session.answer_from_memory('我们谈过什么', [entries], 'Archive fallback')
    assert '历史原话30' in prompts[0] and '历史原话31' not in prompts[0]
    assert '历史原话10' in prompts[1] and '历史原话11' not in prompts[1]
    assert '档案记录了一次安排。 [Q10]' in reply
    cited, other = reply.split('其他参考原话')
    assert '历史原话10' in cited and '历史原话01' not in cited
    assert all(f'历史原话{i:02d}' in other for i in range(1, 10))
    assert '历史原话10' not in other and '历史原话11' not in reply
    assert session.last_generation['memory']['candidate_quotes'] == 30
    assert session.last_generation['memory']['answer_evidence_count'] == 10
    assert session.last_generation['memory']['shown_evidence_count'] == 10
