"""Framework-independent metrics; no fabricated experiment data."""
import csv
import io
import math
from pathlib import Path

from .utils import atomic_json

FIELDS = ['epoch', 'train_loss', 'eval_loss', 'learning_rate', 'global_step', 'epoch_duration_seconds', 'gpu_memory_peak_mb']


class TokenLoss:
    def __init__(self):
        self.total = 0.0
        self.tokens = 0

    def add(self, nll_sum, tokens):
        if tokens <= 0 or not math.isfinite(nll_sum) or nll_sum < 0:
            raise ValueError('Loss requires finite NLL and positive token count')
        self.total += float(nll_sum)
        self.tokens += int(tokens)

    @property
    def mean(self):
        if not self.tokens:
            raise ValueError('No supervised tokens measured')
        return self.total / self.tokens


def warnings_for(rows):
    warnings = []
    if len(rows) >= 3:
        a, b, c = rows[-3:]
        if a['train_loss'] > b['train_loss'] > c['train_loss'] and a['eval_loss'] < b['eval_loss'] < c['eval_loss']:
            warnings.append('Possible overfitting: train loss fell while validation rose for two consecutive epochs.')
    if rows and rows[-1]['eval_loss'] - rows[-1]['train_loss'] > 0.5:
        warnings.append('Validation/train loss gap exceeds heuristic 0.5; inspect data and trends.')
    return warnings


def plot_loss(rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    for key, label, marker in [('train_loss', 'Train', 'o'), ('eval_loss', 'Validation', 's')]:
        ax.plot([r['epoch'] for r in rows], [r[key] for r in rows], marker=marker, label=label)
    ax.set(xlabel='Epoch', ylabel='Assistant token loss', title='Qwen3-4B LoRA')
    ax.legend()
    ax.grid(alpha=0.25)
    temporary = Path(path).with_suffix('.tmp.png')
    fig.savefig(temporary, dpi=300)
    plt.close(fig)
    temporary.replace(path)


def write_metrics(output, rows):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'epoch_metrics.json', rows)
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator='\n')
    writer.writeheader()
    writer.writerows({key: row[key] for key in FIELDS} for row in rows)
    temporary = output / 'epoch_metrics.csv.tmp'
    temporary.write_text(stream.getvalue(), encoding='utf-8')
    temporary.replace(output / 'epoch_metrics.csv')
    plot_loss(rows, output / 'loss_curve.png')
    best = min(rows, key=lambda r: r['eval_loss'])
    report = ['# Training experiment', '', 'Loss = total assistant causal NLL / valid assistant tokens.',
              'Train: observed during optimization. Validation: full held-out split at epoch end.', '',
              f"Best epoch: {best['epoch']}; validation loss: {best['eval_loss']:.6f}.",
              f"Best differs from final epoch: {best['epoch'] != rows[-1]['epoch']}.", '',
              '| Epoch | Train | Validation | Train fell | Validation fell |', '|---|---|---|---|---|']
    for i, row in enumerate(rows):
        previous = rows[i - 1] if i else None
        train_fell = row['train_loss'] < previous['train_loss'] if previous else 'N/A'
        eval_fell = row['eval_loss'] < previous['eval_loss'] if previous else 'N/A'
        report.append(f"| {row['epoch']} | {row['train_loss']:.6f} | {row['eval_loss']:.6f} | {train_fell} | {eval_fell} |")
    report += ['', *warnings_for(rows)]
    (output / 'experiment_report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
