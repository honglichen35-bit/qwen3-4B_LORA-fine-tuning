import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def config_parser(description):
    import argparse
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--config', default=str(ROOT / 'configs/local.yaml'))
    return parser
