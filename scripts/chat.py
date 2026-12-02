"""Offline-capable interactive Qwen3-4B + LoRA inference. No training or merging."""
from pathlib import Path
import json

from _bootstrap import config_parser
from src.chat import MEMORY_CANDIDATE_LIMIT, ChatSession, adapter_config, system_prompt
from src.rag import DEFAULT_EXCERPT_BUDGET, DEFAULT_MIN_SCORE, DEFAULT_TOP_K
from src.utils import load_config


def main():
    parser = config_parser(__doc__)
    parser.add_argument('--adapter', help='Default: configured output_dir/best_checkpoint')
    parser.add_argument('--system-file', help='UTF-8 text prompt; otherwise use the first training sample system message')
    parser.add_argument('--context-limit', type=int, help='Default: training max_length; removes oldest full turns explicitly')
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--greedy', action='store_true', help='Deterministic decoding for comparisons')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-stream', action='store_true', help='Print the decoded answer once; isolate display/streaming issues')
    parser.add_argument('--diagnostics', action='store_true', help='Print actual generated token count and EOS status')
    parser.add_argument('--repetition-penalty', type=float, default=1.0, help='Optional decoding control; 1.0 leaves repetition unpenalized')
    parser.add_argument('--no-repeat-ngram-size', type=int, default=0, help='Optional ngram ban; 0 disables it')
    parser.add_argument('--rag-dir', type=Path, help='Local rag_memory_output directory containing the BGE memory export')
    parser.add_argument('--rag-top-k', type=int, help='Maximum number of distinct memory events (10 normally, 30 with --rag-answer)')
    parser.add_argument('--rag-min-score', type=float, default=DEFAULT_MIN_SCORE, help='Minimum BGE cosine score (tune with local data)')
    parser.add_argument('--rag-token-budget', type=int, default=DEFAULT_EXCERPT_BUDGET, help='Token budget for displayed archive excerpts')
    parser.add_argument('--rag-answer', action='store_true', help='Let Qwen select evidence and generate a cited reply')
    parser.add_argument('--rag-preview', action='store_true', help='Show an explicitly unverified draft if Qwen omits citations')
    parser.add_argument('--rag-show-evidence', action='store_true', help='Show all archive quotes sent to the RAG answer model')
    parser.add_argument('--rag-check', nargs='?', const='', metavar='QUERY', help='Validate the local index and optionally search, without Qwen')
    args = parser.parse_args()
    if args.rag_preview and not args.rag_answer:
        parser.error('--rag-preview requires --rag-answer')
    if args.rag_show_evidence and not args.rag_answer:
        parser.error('--rag-show-evidence requires --rag-answer')
    if args.rag_dir is None and (args.rag_check is not None or args.rag_answer):
        parser.error('--rag-check and --rag-answer require --rag-dir')
    if args.rag_token_budget < 1:
        parser.error('--rag-token-budget must be positive')
    memory = None
    if args.rag_dir is not None:
        from src.rag import MemoryIndex

        try:
            top_k = args.rag_top_k
            if top_k is None:
                top_k = MEMORY_CANDIDATE_LIMIT if args.rag_answer else DEFAULT_TOP_K
            memory = MemoryIndex(args.rag_dir, top_k=top_k, min_score=args.rag_min_score)
            if args.rag_check is not None:
                result = {'counts': {kind: len(rows) for kind, rows in memory.rows.items()}}
                if args.rag_check:
                    result['hits'] = [{'kind': hit.kind, 'event_id': hit.event_id, 'score': round(hit.score, 4),
                                       'excerpts': len(hit.excerpts)} for hit in memory.search(args.rag_check)]
                print(json.dumps(result, indent=2))
                return
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f'RAG setup failed: {exc}')
    config = load_config(args.config)
    adapter = Path(args.adapter) if args.adapter else Path(config['training']['output_dir']) / 'best_checkpoint'
    config = adapter_config(config, adapter)
    prompt = system_prompt(config, args.system_file)
    limit = args.context_limit if args.context_limit is not None else config['training']['max_length']
    if not 0 < args.max_new_tokens < limit:
        parser.error('Require 0 < max-new-tokens < context-limit')
    if args.repetition_penalty < 1 or args.no_repeat_ngram_size < 0:
        parser.error('Require repetition-penalty >= 1 and no-repeat-ngram-size >= 0')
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
    session = ChatSession(model, tokenizer, prompt, limit, args.max_new_tokens, args.greedy,
                          args.repetition_penalty, args.no_repeat_ngram_size, memory=memory,
                          memory_token_budget=args.rag_token_budget, memory_answer=args.rag_answer,
                          memory_preview=args.rag_preview, memory_show_evidence=args.rag_show_evidence)
    print('Ready. /reset: clear chat | /base: base model | /lora: adapter | /exit: quit')
    if memory is not None:
        if args.rag_answer:
            print('Qwen answers with selected memory evidence. /memory <question> to ask; /memory-raw <question> for archive excerpts.')
        else:
            print('Local memory returns archive excerpts. /memory <question> forces lookup.')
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
        command, _, question = user.partition(' ')
        force_memory = command in ('/memory', '/memory-raw')
        if force_memory:
            user = question.strip()
            if memory is None or not user:
                print(f'Usage: {command} <question> (start chat with --rag-dir).')
                continue
        try:
            print('Assistant> ', end='', flush=True)
            streamer = None if args.no_stream else TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
            answer = session.reply(user, streamer, lambda n: print(f'\n[Context: removed {n} oldest complete turn(s)]', flush=True),
                                   force_memory=force_memory, raw_memory=command == '/memory-raw')
            if args.no_stream or session.last_generation.get('memory', {}).get('queried'):
                print(answer)
            if session.last_generation['degenerate_repetition_detected']:
                print('[Repeated output detected; this turn was NOT added to history. Use /reset to clear earlier context.]')
            if args.diagnostics:
                print('[Generation] ' + json.dumps(session.last_generation))
        except torch.cuda.OutOfMemoryError:
            # Do not touch any other server process; only release this process's unused cache.
            torch.cuda.empty_cache()
            print('\nCUDA memory insufficient. Check other jobs or restart with a smaller --context-limit/--max-new-tokens.')
        except ValueError as exc:
            print(f'\n{exc}')


if __name__ == '__main__':
    main()
