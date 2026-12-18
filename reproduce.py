"""Reproduce manuscript analyses from the archived analysis-ready inputs.

Run from the repository root.  Full run refits models; --figures-only uses
the frozen published estimates.  All generated outputs go to ignored results/.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import os

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
DATA = Path('data/reproduction')
RESULTS = Path('results')
TABLES = RESULTS / 'tables'
PUB = Path('publication')
FIGURES = RESULTS / 'figures'


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)


def copy_files(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f, dst / f.name)


def date_agreement(out):
    """Re-aggregate the archived observation-level MTBS and FEDS matches."""
    import pandas as pd
    from preprocessing.validation import summary

    m = pd.read_csv(DATA / 'mtbs_selected_matches.csv.gz')
    f = pd.read_csv(DATA / 'feds_daily_agreement.csv.gz')
    rows = []
    for cutoff in [.1, .25, .5]:
        z = m[m.iou_cutoff.eq(cutoff)]
        rows.append(summary(z.offset, f'MTBS IoU≥{cutoff:g}, all'))
        rows.append(summary(z.loc[z.agreement_fire.eq(True), 'offset'],
                            f'MTBS IoU≥{cutoff:g}, agreement'))
    for label, z in [('FEDS matched daily mode', f),
                     ('FEDS major-growth days', f[f.major_growth.eq(True)]),
                     ('FEDS agreement fires', f[f.agreement_fire.eq(True)]),
                     ('FEDS major growth, agreement',
                      f[f.major_growth.eq(True) & f.agreement_fire.eq(True)])]:
        rows.append(summary(z.offset, label))
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--figures-only', action='store_true',
                   help='Redraw figures and assemble tables from frozen result CSVs.')
    a = p.parse_args()
    if RESULTS.exists() and any(RESULTS.iterdir()):
        p.error('Use a fresh checkout or move the existing results/ folder outside the repository before reproducing. This prevents mixing archived and rerun estimates.')
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    date_agreement(TABLES / 'date_validation/date_agreement_summary.csv')
    states = DATA / 'tl_2023_us_state.zip'
    maps = DATA / 'map_inputs.json'
    speed = RESULTS / 'fired_speed_supplement'
    if a.figures_only:
        copy_files(PUB / 'tables', TABLES)
        copy_files(PUB / 'figure5', RESULTS / 'figure5')
        copy_files(PUB / 'fired_speed', speed)
        run('run.py', '--figures-only')
        from src.figures import style
        from src.supplement_figures import (plot_supplement, plot_balance,
            plot_exposure_patterns, plot_origin, plot_date_agreement, plot_permutation)
        from src.data import ANALYSIS, prepare
        from robustness import plot_confounding
        import pandas as pd
        import json
        import hashlib
        meta = json.loads((TABLES / 'run_metadata.json').read_text())
        with ANALYSIS.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != meta['input_sha256']:
                raise ValueError('Frozen results were fitted to a different analysis archive.')
        settings = meta['args']
        d = prepare(ANALYSIS, settings['threshold'], settings['source_units'], settings['legacy'])
        style()
        c = pd.read_csv(TABLES / 'unmeasured_confounding.csv').set_index('model', drop=False)
        plot_confounding(c.loc[['Primary','Progression-adjusted']].to_dict('records'), FIGURES)
        plot_supplement(TABLES, FIGURES)
        plot_balance(TABLES, FIGURES)
        plot_exposure_patterns(d[d.agreement], TABLES, FIGURES)
        plot_origin(TABLES, FIGURES)
        plot_date_agreement(TABLES, FIGURES)
        plot_permutation(TABLES, FIGURES)
        from fired_speed_supplement import make_figure
        make_figure(speed)
    else:
        run('robustness.py')
        run('fired_speed_supplement.py', '--matches',
            DATA / 'fired_speed_matches.csv.gz')
    run('-m', 'src.descriptive_figures', '--stage', 'all', '--states', states,
        '--inputs', maps)
    args = ['figure5.py', '--states', states, '--inputs', maps]
    if a.figures_only:
        args.append('--figures-only')
    run(*args)
    for ext in ('pdf', 'png', 'svg'):
        shutil.copy2(speed / f'FigS13_fired_speed.{ext}', FIGURES)
    run('supplement_tables.py')
    run('-m', 'src.case_study', '--input', DATA / 'fig_s1_daily.gpkg', '--out', FIGURES)
    print('Finished: results/figures, results/tables, results/manuscript_tables')


if __name__ == '__main__':
    main()
