"""Explicit platform opt-in and an actual BF16 CUDA backward probe."""
import os
import platform


def require_training_platform(allow_windows=False, system=None):
    system = system or platform.system()
    if system == 'Windows' and not allow_windows:
        raise RuntimeError('Windows training requires explicit --allow-windows-training on the intended GPU machine')
    if system not in ('Windows', 'Linux'):
        raise RuntimeError(f'Unsupported training platform: {system}')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise RuntimeError('Single GPU/process only')


def probe_cuda_bf16():
    """No weights; test GEMM, SDPA, cross entropy and backward on a tiny tensor."""
    import torch
    import torch.nn.functional as F
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: install a CUDA PyTorch wheel in the active environment')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA device does not support required BF16')
    # Do not perturb training RNG state when this function is reused in-process.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        q = torch.randn(1, 2, 16, 32, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn_like(q, requires_grad=True)
        v = torch.randn_like(q, requires_grad=True)
        weight = torch.randn(32, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            logits = attention @ weight
            loss = F.cross_entropy(logits.float().reshape(-1, 64), torch.zeros(32, device='cuda', dtype=torch.long))
        loss.backward()
        torch.cuda.synchronize()
        if not torch.isfinite(loss).item() or not all(t.grad is not None and torch.isfinite(t.grad).all().item() for t in (q, k, v, weight)):
            raise RuntimeError('BF16 CUDA forward/backward produced invalid values')
        free, total = torch.cuda.mem_get_info()
        return {'passed': True, 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
                'torch_cuda': torch.version.cuda, 'free_memory_mb': free / 1024**2,
                'total_memory_mb': total / 1024**2, 'bf16_sdpa_backward': True}
