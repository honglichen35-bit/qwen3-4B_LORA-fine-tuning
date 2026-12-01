import importlib.metadata
import platform
import subprocess
import sys

from _bootstrap import ROOT, config_parser
from src.utils import atomic_json


def environment():
    result = {'python': sys.version, 'platform': platform.platform(), 'packages': {}}
    for package in ('torch', 'transformers', 'trl', 'peft', 'accelerate', 'datasets', 'tokenizers', 'tensorboard'):
        try:
            result['packages'][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result['packages'][package] = None
    try:
        gpu = subprocess.run(['nvidia-smi'], capture_output=True, text=True, check=False)
        result['nvidia_smi'] = gpu.stdout + gpu.stderr
    except FileNotFoundError:
        result['nvidia_smi'] = 'not installed'
    try:
        import torch
        result.update(cuda_available=torch.cuda.is_available(), torch_cuda=torch.version.cuda,
                      bf16=torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
                      gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
    except ImportError:
        result['cuda_available'] = False
    return result


if __name__ == '__main__':
    import json
    parser = config_parser('Record actual runtime; no model loading')
    parser.add_argument('--require-gpu', action='store_true')
    args = parser.parse_args()
    result = environment()
    atomic_json(ROOT / 'outputs/environment.json', result)
    print(json.dumps(result, indent=2))
    if args.require_gpu and (not result.get('cuda_available') or not result.get('bf16')):
        raise SystemExit('CUDA/BF16 unavailable; stopping')
