"""Download only revision-pinned OFFICIAL Qwen3-4B tokenizer assets."""
import json
import urllib.request

from _bootstrap import ROOT, config_parser
from src.utils import atomic_json, file_hash


def fetch(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'qwen3-lora-local-check/1.0'})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


if __name__ == '__main__':
    parser = config_parser(__doc__)
    parser.add_argument('--no-proxy', action='store_true', help='Direct HTTPS if local proxy is unavailable')
    if parser.parse_args().no_proxy:
        urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
    metadata = json.loads(fetch('https://huggingface.co/api/models/Qwen/Qwen3-4B'))
    revision = metadata['sha']
    destination = ROOT / 'cache/qwen3-4b-tokenizer'
    destination.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in ('tokenizer.json', 'tokenizer_config.json'):
        path = destination / name
        path.write_bytes(fetch(f'https://huggingface.co/Qwen/Qwen3-4B/resolve/{revision}/{name}'))
        json.loads(path.read_text(encoding='utf-8'))
        hashes[name] = file_hash(path)
    atomic_json(destination / 'provenance.json', {'model': 'Qwen/Qwen3-4B', 'revision': revision,
                                                'sha256': hashes, 'weights_downloaded': False})
    print(json.dumps({'revision': revision, 'sha256': hashes}, indent=2))
