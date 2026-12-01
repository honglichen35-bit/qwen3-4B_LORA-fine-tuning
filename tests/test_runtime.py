import pytest

from src.runtime import probe_cuda_bf16, require_training_platform


def test_windows_training_requires_explicit_opt_in(monkeypatch):
    monkeypatch.setenv('WORLD_SIZE', '1')
    with pytest.raises(RuntimeError, match='explicit --allow-windows-training'):
        require_training_platform(system='Windows')
    require_training_platform(allow_windows=True, system='Windows')


def test_platform_and_single_process(monkeypatch):
    monkeypatch.setenv('WORLD_SIZE', '1')
    require_training_platform(system='Linux')
    with pytest.raises(RuntimeError, match='Unsupported'):
        require_training_platform(allow_windows=True, system='Darwin')
    monkeypatch.setenv('WORLD_SIZE', '2')
    with pytest.raises(RuntimeError, match='Single GPU'):
        require_training_platform(allow_windows=True, system='Windows')


def test_gpu_probe_rejects_cpu(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA unavailable'):
        probe_cuda_bf16()


def test_gpu_probe_rejects_non_bf16(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda: False)
    with pytest.raises(RuntimeError, match='BF16'):
        probe_cuda_bf16()


def test_windows_config_preserves_effective_batch(monkeypatch):
    from src.utils import load_config
    monkeypatch.setenv('TRAIN_FILE', 'data/train.jsonl')
    monkeypatch.setenv('VAL_FILE', 'data/validation.jsonl')
    config = load_config('configs/windows.example.yaml')
    training = config['training']
    assert training['per_device_train_batch_size'] == 1
    assert training['gradient_accumulation_steps'] == 16
    assert training['output_dir'] == 'outputs/qwen3_4b_lora_windows'
