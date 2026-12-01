"""Offline-capable interactive Qwen3-4B + LoRA inference. No training or merging."""
from pathlib import Path

from _bootstrap import config_parser
from src.chat import ChatSession, adapter_config, system_prompt
from src.utils import load_config


def main():
    parser = config_parser(__doc__)
    parser.add_argument('--adapter', help='Default: configured output_dir/best_checkpoint')
    parser.add_argument('--system-file', help='UTF-8 text prompt; otherwise use the first training sample system message')
    parser.add_argument('--context-limit', type=int, help='Default: training max_length; removes oldest full turns explicitly')
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--greedy', action='store_true', help='Deterministic decoding for comparisons')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    config = load_config(args.config)
    adapter = Path(args.adapter) if args.adapter else Path(config['training']['output_dir']) / 'best_checkpoint'
    config = adapter_config(config, adapter)
    prompt = system_prompt(config, args.system_file)
    limit = args.context_limit if args.context_limit is not None else config['training']['max_length']
    if not 0 < args.max_new_tokens < limit:
        parser.error('Require 0 < max-new-tokens < context-limit')
    from src.data_loader import load_tokenizer
    from src.model_loader import load_model
    from peft import PeftModel
    from transformers import TextStreamer, set_seed
    import torch
    tokenizer = load_tokenizer(config)
    set_seed(args.seed)
    print(f'Loading {config["model"]["name"]} ({config["model"].get("revision", "main")}) + {adapter}', flush=True)
    model = PeftModel.from_pretrained(load_model(config), str(adapter), is_trainable=False).to('cuda')
    model.eval()
    model.config.use_cache = True
    session = ChatSession(model, tokenizer, prompt, limit, args.max_new_tokens, args.greedy)
    print('Ready. /reset: clear chat | /base: base model | /lora: adapter | /exit: quit')
    print('System prompt: ' + (str(args.system_file) if args.system_file else 'first training sample system message'))
    while True:
        try:
            user = input('You> ').strip()
        except (EOFError, KeyboardInterrupt):
            print('\nChat closed.')
            return
        if not user:
            continue
        if user == '/exit':
            return
        if user == '/reset':
            session.reset()
            print('Conversation cleared.')
            continue
        if user in ('/base', '/lora'):
            session.set_base(user == '/base')
            print(('Base model' if session.base else 'LoRA adapter') + '; conversation cleared.')
            continue
        try:
            print('Assistant> ', end='', flush=True)
            streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
            session.reply(user, streamer, lambda n: print(f'\n[Context: removed {n} oldest complete turn(s)]', flush=True))
        except torch.cuda.OutOfMemoryError:
            # Do not touch any other server process; only release this process's unused cache.
            torch.cuda.empty_cache()
            print('\nCUDA memory insufficient. Check other jobs or restart with a smaller --context-limit/--max-new-tokens.')
        except ValueError as exc:
            print(f'\n{exc}')


if __name__ == '__main__':
    main()
