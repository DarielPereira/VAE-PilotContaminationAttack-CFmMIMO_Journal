import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cfpca.paper_figures import make_paper_figures


def main():
    ap = argparse.ArgumentParser(description='Paper figures from the stored results.')
    ap.add_argument('--results', default=str(ROOT / 'results'))
    ap.add_argument('--figures', default=str(ROOT / 'figures'))
    args = ap.parse_args()
    made = make_paper_figures(Path(args.results), Path(args.figures))
    print(f'{len(made)} figures in {args.figures}: ' + ', '.join(made))


if __name__ == '__main__':
    main()
