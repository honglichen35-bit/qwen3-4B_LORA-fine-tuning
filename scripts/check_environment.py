import importlib.metadata
import platform
import subprocess
import sys

from _bootstrap import ROOT, config_parser
from src.utils import atomic_json
from src.runtime import probe_cuda_bf16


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
    parser.add_argument('--gpu-test', action='store_true', help='Run actual BF16 GEMM/SDPA/CE backward, no model weights')
    args = parser.parse_args()
    result = environment()
    probe_failed = False
    if args.gpu_test:
        try:
            result['gpu_probe'] = probe_cuda_bf16()
        except Exception as exc:
            probe_failed = True
            result['gpu_probe'] = {'passed': False, 'error': str(exc)}
    atomic_json(ROOT / 'outputs/environment.json', result)
    print(json.dumps(result, indent=2))
    if probe_failed:
        raise SystemExit('GPU BF16 forward/backward probe failed; do not start formal training')
    if args.require_gpu and (not result.get('cuda_available') or not result.get('bf16')):
        raise SystemExit('CUDA/BF16 unavailable; stopping')
