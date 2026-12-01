from _bootstrap import config_parser
from src.utils import atomic_json, load_config

if __name__ == '__main__':
    from src.evaluator import evaluate_adapter
    parser = config_parser('Full validation assistant-only loss for a saved adapter (GPU)')
    parser.add_argument('--adapter', required=True)
    parser.add_argument('--output', default='outputs/evaluation/metrics.json')
    args = parser.parse_args()
    metrics = evaluate_adapter(load_config(args.config), args.adapter)
    atomic_json(args.output, metrics)
    print(metrics)
