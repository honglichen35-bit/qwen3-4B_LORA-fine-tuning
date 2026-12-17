"""Offline Qwen3.8 teacher training, candidate generation and Qwen3 student data preparation."""
import json
from pathlib import Path

from _bootstrap import config_parser
from src.data_loader import load_tokenizer
from src.distillation import fingerprint, mix, prepare_sources, prompt_pool, source_identity
from src.runtime import probe_cuda_bf16, require_training_platform
from src.teacher import generate, train_teacher, training_data
from src.utils import load_config, read_settings


def main():
    parser = config_parser(__doc__)
    parser.set_defaults(config='configs/distill.yaml')
    parser.add_argument('stage', choices=['prepare', 'preflight', 'probe', 'train', 'generate', 'mix'])
    parser.add_argument('--student-config', default='configs/student.yaml')
    parser.add_argument('--teacher-tokenizer', help='Local official tokenizer for offline preflight')
    parser.add_argument('--limit', type=int, default=300, help='Candidate count, 0 for all eligible questions')
    parser.add_argument('--base', action='store_true', help='Use unadapted teacher in generate/mix')
    parser.add_argument('--resume', help='Teacher checkpoint for train')
    parser.add_argument('--allow-windows-training', action='store_true')
    args = parser.parse_args()
    if args.limit < 0 or (args.resume and args.stage != 'train'):
        parser.error('Use nonnegative --limit and --resume only with train')
    if args.base and args.stage not in ('generate', 'mix'):
        parser.error('--base applies to generate and mix')
    config = read_settings(args.config)
    settings = config['teacher']
    if settings['name'] != 'Qwen/Qwen3.8-27B':
        parser.error('Expected Qwen/Qwen3.8-27B')
    system, train, validation, held_out = prepare_sources(config)
    if args.stage in ('prepare', 'generate', 'mix'):
        pool = prompt_pool(config, train, held_out)
        questions = pool[:args.limit or None]
        print('Eligible prompts:', len(pool), 'requested subset:', len(questions))
        if args.stage == 'prepare':
            return
        if args.stage == 'mix':
            root = Path(config['run_dir'])
            folder = root / ('base_candidates' if args.base else 'candidates')
            manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
            if (manifest['sources'] != source_identity(config) or manifest['teacher'] != settings
                    or manifest['seed'] != config['seed'] or manifest['base'] != args.base):
                raise ValueError('Generation manifest differs from current run')
            candidates = []
            for question in questions:
                path = folder / (fingerprint(question) + '.json')
                if not path.is_file():
                    parser.error('Run generate with the same --limit and --base first')
                item = json.loads(path.read_text(encoding='utf-8'))
                if item['question'] != question:
                    raise ValueError(f'Candidate prompt changed: {path}')
                if not item.get('exclude', False):
                    candidates.append(item)
            student = load_config(args.student_config)
            destination = Path(student['data']['train_file']).parent
            if (destination / 'train.jsonl' != Path(student['data']['train_file'])
                    or destination / 'validation.jsonl' != Path(student['data']['validation_file'])):
                parser.error('Student data must use train.jsonl and validation.jsonl in one new directory')
            report = mix(config, train, validation, system, held_out, candidates, load_tokenizer(student),
                         student['training']['max_length'], destination)
            print(json.dumps(report, indent=2))
            return

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_tokenizer or settings['name'],
                                              revision=settings['revision'], trust_remote_code=False)
    if not tokenizer.is_fast or not tokenizer.chat_template or tokenizer.eos_token_id != 248046:
        raise ValueError('Expected official Qwen3.8 tokenizer with chat template and im_end EOS')
    if args.stage == 'generate':
        print(probe_cuda_bf16())
        generate(config, tokenizer, system, questions, args.base)
        return
    training, valid = training_data(config, train, validation, tokenizer)
    if args.stage == 'preflight':
        return
    require_training_platform(args.allow_windows_training)
    print(probe_cuda_bf16())
    train_teacher(config, tokenizer, training, valid, args.stage == 'probe', args.resume)


if __name__ == '__main__':
    main()
