import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_settings(path):
    import yaml
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env', override=False, encoding='utf-8-sig')
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8'))

    def expand(value):
        if isinstance(value, dict):
            return {k: expand(v) for k, v in value.items()}
        if isinstance(value, list):
            return [expand(v) for v in value]
        if isinstance(value, str):
            def replace(match):
                key = match[1]
                if not os.environ.get(key):
                    raise ValueError(f'Missing environment variable: {key}')
                return os.environ[key]
            return re.sub(r'\$\{([A-Z_]+)\}', replace, value)
        return value

    return expand(config)


def load_config(path):
    config = read_settings(path)
    if config['model']['name'] != 'Qwen/Qwen3-4B':
        raise ValueError('This project requires Qwen/Qwen3-4B')
    for key in ('max_length', 'per_device_train_batch_size', 'gradient_accumulation_steps', 'num_train_epochs'):
        if not isinstance(config['training'][key], int) or config['training'][key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    return config


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()
