import json

from _bootstrap import ROOT, config_parser
from src.data_loader import encode_record, load_tokenizer, read_jsonl
from src.utils import atomic_json, load_config


def analyze(config, tokenizer):
    result = {}
    for key in ('train_file', 'validation_file'):
        lengths = sorted(len(encode_record(r, tokenizer)[0]['input_ids']) for r in read_jsonl(config['data'][key]))
        result[key] = {'samples': len(lengths), 'min': min(lengths), 'max': max(lengths),
                       'mean': sum(lengths) / len(lengths),
                       **{f'p{p}': lengths[min(len(lengths)-1, int((len(lengths)-1)*p/100))] for p in (50, 90, 95, 99)},
                       'over_limit': sum(n > config['training']['max_length'] for n in lengths)}
    return result


if __name__ == '__main__':
    config = load_config(config_parser(__doc__).parse_args().config)
    result = analyze(config, load_tokenizer(config))
    atomic_json(ROOT / 'outputs/token_lengths.json', result)
    print(json.dumps(result, indent=2))
    if any(r['over_limit'] for r in result.values()):
        raise SystemExit('Overlength samples detected: explicitly adjust max_length; no truncation performed')
