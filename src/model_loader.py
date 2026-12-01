def load_model(config):
    import torch
    from transformers import AutoModelForCausalLM
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Formal training requires a CUDA GPU with BF16 support')
    model = AutoModelForCausalLM.from_pretrained(
        config['model']['name'], revision=config['model'].get('revision', 'main'),
        torch_dtype=torch.bfloat16, attn_implementation='sdpa', trust_remote_code=False,
    )
    model.config.use_cache = False
    return model
