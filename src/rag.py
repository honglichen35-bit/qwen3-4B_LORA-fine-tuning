"""Read-only search over the existing BGE memory export."""
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .utils import file_hash

DIMENSION = 512
ROW_BYTES = DIMENSION * 4
DEFAULT_MIN_SCORE = 0.45
DEFAULT_TOP_K = 10
DEFAULT_EXCERPT_BUDGET = 4096
CONTEXT_NEIGHBORS = 3
QUERY_PREFIX = '为这个句子生成表示以用于检索相关文章：'
MODEL_DIR = 'models/bge-small-zh-v1.5'
MESSAGES = 'intermediate/sorted_messages.jsonl'
INDEXES = {'event': 'processed/event_embeddings.jsonl', 'dialogue': 'processed/memory_chunks.jsonl'}
SPEAKERS = {'boyfriend': '男友', 'girlfriend': '女友', 'unknown': '未知身份'}
MEMORY_QUESTION = re.compile(r'还记得|记不记得|查(?:一下|下)?(?:之前|以前|聊天记录|旧聊天)|'
                             r'(?:以前|之前|上次|那天|当时|过去).{0,18}(?:聊过|说过|提过|说了|聊了|是什么时候)|'
                             r'(?:前年|去年|今年|暑假|\d{1,2}月).{0,18}(?:做过|干过|玩过|去过)|'
                             r'(?:我们|咱们|我俩|我和你|你和我).{0,20}(?:去过|有没(?:有)?去|有没有去|去没去|去了.{0,12}[吗？?])')
DESTINATION = re.compile(r'(?:去过|有没(?:有)?去|去没去|去了)([^，。！？?,\n]{2,24}?)(?:玩(?:过)?|旅游(?:过)?)?(?:吗|么|没有)\s*[？?。]?$')
OPEN_DESTINATION = re.compile(r'哪|什么|哪些|多少|那里|这里|这儿|那儿')
ARCHIVE_YEAR = re.compile(r'(?<!\d)((?:19|20)\d{2})\s*年|前年|去年|今年')
ARCHIVE_MONTH = re.compile(r'(?<!\d)(1[0-2]|0?[1-9])\s*月')


def archive_constraints(query):
    """Extract supported place and calendar constraints from a recall question."""
    destination = DESTINATION.search(query)
    term = destination[1].strip() if destination else ''
    if OPEN_DESTINATION.search(term):
        term = ''
    year_match = ARCHIVE_YEAR.search(query)
    year = None
    if year_match:
        year = int(year_match[1]) if year_match[1] else date.today().year + {'前年': -2, '去年': -1, '今年': 0}[year_match[0]]
    month_match = ARCHIVE_MONTH.search(query)
    months = (f'{int(month_match[1]):02d}',) if month_match else ()
    if not months and '暑假' in query:
        months = ('07', '08')
    return term, year, months


def matches_archive_date(timestamp, year, months):
    if year is None and not months:
        return True
    if not timestamp:
        return False
    return ((year is None or timestamp.startswith(f'{year:04d}-'))
            and (not months or timestamp[5:7] in months))


def read_jsonl(path):
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def check_hash(path, expected):
    if not path.is_file():
        raise ValueError(f'Missing RAG file: {path}')
    if file_hash(path) != expected:
        raise ValueError(f'RAG file checksum mismatch: {path}')


class LocalBGE:
    """Match the exporter: CPU, no truncation, query prefix, CLS and L2."""

    def __init__(self, model_dir):
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False,
                                               use_safetensors=True).to('cpu').eval()

    def encode_queries(self, queries):
        import torch

        encoded = self.tokenizer([QUERY_PREFIX + query for query in queries], padding=True,
                                 truncation=False, return_tensors='pt', verbose=False)
        if encoded['input_ids'].shape[-1] > 512:
            raise ValueError('RAG query exceeds the BGE 512-token limit. Use /memory with a shorter question.')
        with torch.inference_mode():
            hidden = self.model(**encoded).last_hidden_state[:, 0, :]
            return torch.nn.functional.normalize(hidden.float(), p=2, dim=1).numpy()


@dataclass(frozen=True)
class MemoryHit:
    kind: str
    event_id: str
    score: float
    excerpts: tuple


class MemoryIndex:
    def __init__(self, directory, *, top_k=DEFAULT_TOP_K, min_score=DEFAULT_MIN_SCORE):
        import numpy as np

        if top_k < 1 or not 0 <= min_score <= 1:
            raise ValueError('Require RAG top-k >= 1 and min-score in [0, 1]')
        root = Path(directory).expanduser().resolve()
        self.model_dir = root / MODEL_DIR
        self.top_k = top_k
        self.min_score = min_score
        self.backend = None
        manifest_path = root / 'models/embedding_config.json'
        if not manifest_path.is_file():
            raise ValueError(f'Missing RAG manifest: {manifest_path}')
        config = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
        contract = {'schema_version': '4.0', 'model': 'BAAI/bge-small-zh-v1.5', 'dimension': DIMENSION,
                    'row_bytes': ROW_BYTES, 'byte_order': 'little', 'dtype': 'float32', 'normalization': 'L2',
                    'query_prefix': QUERY_PREFIX, 'passage_prefix': '', 'max_tokens_including_special': 512,
                    'pooling': 'last_hidden_state[:,0,:] (CLS)', 'offset_units': 'unicode_codepoints',
                    'truncation': False}
        for key, expected in contract.items():
            if config.get(key) != expected:
                raise ValueError(f'Unsupported RAG embedding contract: {key}')
        for name in ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json',
                     'special_tokens_map.json', 'vocab.txt'):
            check_hash(self.model_dir / name, config['model_files_sha256'][name])

        self.rows, self.vectors = {}, {}
        self.dialogue_by_event = defaultdict(list)
        message_ids = set()
        all_vector_ids = set()
        for kind, metadata in INDEXES.items():
            vector_path = f'embeddings/{kind}_vectors.f32'
            for name in (metadata, vector_path):
                check_hash(root / name, config['artifact_sha256'][name])
            rows = list(read_jsonl(root / metadata))
            if not rows or len(rows) != config['counts'][kind] or (root / vector_path).stat().st_size != len(rows) * ROW_BYTES:
                raise ValueError(f'RAG index size mismatch: {kind}')
            for i, row in enumerate(rows):
                if (row['kind'], row['embedding_row'], row['embedding_byte_offset'], row['embedding_file']) != (kind, i, i * ROW_BYTES, vector_path):
                    raise ValueError(f'RAG vector alignment mismatch: {kind} row {i}')
                ids = list(dict.fromkeys(part['message_id'] for part in row['parts']))
                if not ids or ids != row['source_message_ids'] or row['vector_id'] in all_vector_ids:
                    raise ValueError(f'Invalid RAG source metadata: {kind} row {i}')
                all_vector_ids.add(row['vector_id'])
                message_ids.update(ids)
                if kind == 'dialogue':
                    self.dialogue_by_event[row['event_id']].append(row)
            values = np.memmap(root / vector_path, dtype='<f4', mode='r', shape=(len(rows), DIMENSION))
            if not np.isfinite(values).all() or not np.allclose(np.linalg.norm(values, axis=1), 1.0, atol=1e-5):
                raise ValueError(f'Invalid or non-normalized RAG vectors: {kind}')
            self.rows[kind], self.vectors[kind] = rows, values

        check_hash(root / MESSAGES, config['source_hashes']['messages'])
        self.messages = {}
        for message in read_jsonl(root / MESSAGES):
            mid = message['message_id']
            if mid not in message_ids:
                continue
            if mid in self.messages or message['privacy']['status'] not in ('unchanged', 'redacted'):
                raise ValueError(f'Invalid or excluded RAG source message: {mid}')
            self.messages[mid] = (message['speaker'], message['timestamp_iso'], message['semantic_content'])
        if message_ids != set(self.messages):
            raise ValueError('RAG index references missing source messages')
        self.message_order = {mid: i for i, mid in enumerate(self.messages)}

    def excerpts(self, row):
        for part in row['parts']:
            mid = part['message_id']
            speaker, timestamp, semantic_text = self.messages[mid]
            start, end = part['char_start'], part['char_end']
            if (part['speaker'] != speaker or part['source_field'] != 'semantic_content'
                    or not isinstance(semantic_text, str) or not 0 <= start < end <= len(semantic_text)
                    or semantic_text[start:end] != part['text']):
                raise ValueError(f'RAG source span mismatch: {mid}')
            yield {'message_id': mid, 'speaker': SPEAKERS[speaker], 'archive_time': timestamp,
                   'quote': semantic_text[start:end]}

    def search(self, query):
        import numpy as np

        if not query.strip():
            raise ValueError('RAG query is empty')
        if self.backend is None:
            self.backend = LocalBGE(self.model_dir)
        query_vector = self.backend.encode_queries([query])
        if (query_vector.shape != (1, DIMENSION) or not np.isfinite(query_vector).all()
                or not np.isclose(np.linalg.norm(query_vector), 1.0, atol=1e-5)):
            raise ValueError('Invalid BGE query embedding')
        term, year, months = archive_constraints(query)
        candidates = []
        for kind, values in self.vectors.items():
            scores = values @ query_vector[0]
            candidates.extend((float(scores[i]), kind, int(i)) for i in np.flatnonzero(scores >= self.min_score))
        candidates.sort(key=lambda hit: (-hit[0], hit[1] != 'dialogue', hit[2]))
        events, seen_messages, hits = set(), set(), []
        for score, kind, index in candidates:
            row = self.rows[kind][index]
            if row['event_id'] in events:
                continue
            excerpts = tuple(quote for quote in self.excerpts(row) if quote['message_id'] not in seen_messages
                             and (not term or term in quote['quote'])
                             and matches_archive_date(quote['archive_time'], year, months))
            if not excerpts:
                continue
            events.add(row['event_id'])
            seen_messages.update(quote['message_id'] for quote in excerpts)
            hits.append(MemoryHit(kind, row['event_id'], score, excerpts))
            if len(hits) == self.top_k:
                break
        return hits

    def with_context(self, hit, seen, year, months):
        """Include nearby indexed messages from the same event in archive order."""
        anchors = {item['message_id'] for item in hit.excerpts}
        nearby_quotes = {item['message_id']: item for item in hit.excerpts}
        for row in self.dialogue_by_event.get(hit.event_id, []):
            for item in self.excerpts(row):
                nearby_quotes.setdefault(item['message_id'], item)
        ordered = sorted(nearby_quotes, key=self.message_order.__getitem__)
        positions = {mid: i for i, mid in enumerate(ordered)}
        selected = set()
        for mid in anchors:
            i = positions[mid]
            selected.update(ordered[max(0, i - CONTEXT_NEIGHBORS):i + CONTEXT_NEIGHBORS + 1])
        return tuple(nearby_quotes[mid] for mid in ordered if mid in selected
                     and (mid in anchors or mid not in seen)
                     and matches_archive_date(nearby_quotes[mid]['archive_time'], year, months))
