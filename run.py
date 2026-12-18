"""Fit the primary binary and continuous models and generate Figures 3–4."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')

from src.data import ANALYSIS, prepare, audit
from src.primary import primary, relative_growth
from src import dose
from src.figures import fig3, fig4, style


def arguments(description, default_out='results'):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--data', type=Path, default=ANALYSIS)
    parser.add_argument('--out', type=Path, default=Path(default_out))
    parser.add_argument('--bootstrap', type=int, default=200)
    # These are fixed for the manuscript. Alternative thresholds are tested in robustness.py.
    parser.set_defaults(threshold=100, source_units='ft2', legacy=False)
    return parser


def output_dirs(out):
    tables = out / 'tables'
    figures = out / 'figures'
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    return (tables, figures)


def primary_results(args, tables, figures):
    if args.bootstrap < 1:
        raise ValueError('Use at least one bootstrap replicate.')
    with args.data.open('rb') as f:
        fingerprint = hashlib.file_digest(f, 'sha256').hexdigest()
    metadata = {
        'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'input_sha256': fingerprint,
    }
    (tables / 'run_metadata.json').write_text(json.dumps(metadata, indent=2))
    d = prepare(args.data, args.threshold, args.source_units)
    a = audit(d, tables, args.threshold, args.source_units)
    print('Binary encounter models', flush=True)
    primary(a, tables)
    print('Continuous positive-dose models', flush=True)
    dose.run(a, tables, args.bootstrap)
    relative_growth(a, tables, args.bootstrap)
    style()
    fig3(tables, figures)
    fig4(tables, figures, args.data)
    return (d, a)


def main():
    parser = arguments(__doc__)
    parser.add_argument(
        '--figures-only',
        action='store_true',
        help='Plot the existing primary results without refitting.'
    )
    args = parser.parse_args()
    tables, figures = output_dirs(args.out)
    if args.figures_only:
        style()
        fig3(tables, figures)
        fig4(tables, figures, args.data)
    else:
        primary_results(args, tables, figures)
    print(f'Finished: {args.out.resolve()}')


if __name__ == '__main__':
    main()
