import json
from pathlib import Path

from _bootstrap import config_parser
from src.loss_metrics import plot_loss

if __name__ == '__main__':
    parser = config_parser('Regenerate PNG from real epoch metrics')
    parser.add_argument('--metrics', default='outputs/qwen3_4b_lora/epoch_metrics.json')
    args = parser.parse_args()
    path = Path(args.metrics)
    plot_loss(json.loads(path.read_text(encoding='utf-8')), path.with_name('loss_curve.png'))
