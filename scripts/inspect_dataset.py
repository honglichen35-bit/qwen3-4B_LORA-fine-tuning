import hashlib
import json

from _bootstrap import ROOT, config_parser
from src.data_loader import read_jsonl
from src.utils import atomic_json, file_hash, load_config


def inspect(config):
    splits, hashes = {}, {}
    for split, key in [('train', 'train_file'), ('validation', 'validation_file')]:
        records = read_jsonl(config['data'][key])
        fingerprints = [hashlib.sha256(json.dumps(r, sort_keys=True, ensure_ascii=False).encode()).hexdigest() for r in records]
        hashes[split] = set(fingerprints)
        splits[split] = {'samples': len(records), 'assistant_turns': sum(sum(m['role'] == 'assistant' for m in r['messages']) for r in records),
                         'duplicates': len(records) - len(hashes[split]), 'sha256': file_hash(config['data'][key])}
    overlap = len(hashes['train'] & hashes['validation'])
    result = {'splits': splits, 'cross_split_duplicates': overlap}
    if overlap:
        raise ValueError(f'Train/validation leakage: {overlap} identical samples')
    return result


if __name__ == '__main__':
    result = inspect(load_config(config_parser(__doc__).parse_args().config))
    atomic_json(ROOT / 'outputs/data_inspection.json', result)
    print(json.dumps(result, indent=2))
