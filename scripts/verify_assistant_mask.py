import json

from _bootstrap import ROOT, config_parser
from src.data_loader import encode_record, load_tokenizer, read_jsonl
from src.utils import atomic_json, load_config


def verify(config, tokenizer):
    result = {}
    for key in ('train_file', 'validation_file'):
        counts, tokens, total = [], 0, 0
        for record in read_jsonl(config['data'][key]):
            encoded, turns = encode_record(record, tokenizer, config['training']['max_length'])
            assert len(turns) == sum(m['role'] == 'assistant' for m in record['messages'])
            assert all(label in (-100, token) for token, label in zip(encoded['input_ids'], encoded['labels']))
            counts.extend(turns)
            tokens += sum(turns)
            total += len(encoded['input_ids'])
        result[key] = {'assistant_turns_verified': len(counts), 'supervised_tokens': tokens,
                       'masked_tokens': total - tokens, 'min_tokens_per_assistant': min(counts), 'passed': True}
    return result


if __name__ == '__main__':
    config = load_config(config_parser(__doc__).parse_args().config)
    result = verify(config, load_tokenizer(config))
    atomic_json(ROOT / 'outputs/assistant_mask_verification.json', result)
    print(json.dumps(result, indent=2))
