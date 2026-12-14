"""Compararea rulărilor CRNN: fără augmentare (referința) și cu augmentare generativă, pe același set de test.

Rulare (după ``src.train`` și ``src.test`` pentru fiecare rulare):
    python -m src.compare --runs checkpoints/crnn checkpoints/crnn_gan --names "fără augmentare" "cu GAN" --data_dir data

Fiecare folder de rulare trebuie să conțină ``history.json``, ``best.pt``, ``test_metrics.json`` și
``test_predictions.csv``. Prima rulare este referința față de care se calculează diferențele.

Rezultate, în ``--out_dir`` (implicit ``outputs/augmentation``):
- ``comparison.md`` - tabelul cu metricile pe test și analiza pe cuvinte (și afișat în consolă);
- ``comparison_curves.png`` - CER pe validare și loss pe train/validare pe epoci, pentru toate rulările;
- ``comparison_by_length.png`` - CER pe test în funcție de lungimea cuvântului;
- ``comparison_vocabulary.png`` - CER pe test pentru cuvintele care apar / nu apar în textele de antrenare
  (GAN-ul generează doar cuvinte din train, deci augmentarea poate ajuta diferit cele două grupuri).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.checkpoint import load_checkpoint
from src.utils import character_error_rate

LENGTH_BUCKETS = [(1, 1), (2, 3), (4, 5), (6, 7), (8, 10), (11, 100)]
LENGTH_LABELS = ['1', '2-3', '4-5', '6-7', '8-10', '11+']


def parse_args():
    p = argparse.ArgumentParser(description='Compararea rulărilor CRNN (fără / cu augmentare generativă)')
    p.add_argument('--runs', nargs='+', required=True, help='folderele rulărilor; prima este referința')
    p.add_argument('--names', nargs='+', default=None, help='numele rulărilor în tabel și grafice')
    p.add_argument('--data_dir', default=None, help='opțional: pentru analiza cuvintelor din / din afara train')
    p.add_argument('--out_dir', default='outputs/augmentation')
    return p.parse_args()


def load_run(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    missing = [f for f in ['history.json', 'best.pt', 'test_metrics.json', 'test_predictions.csv']
               if not (run_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f'În {run_dir} lipsesc: {", ".join(missing)} (rulați src.train și src.test)')
    checkpoint = load_checkpoint(run_dir / 'best.pt')
    with open(run_dir / 'test_predictions.csv', encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    return {
        'dir': run_dir,
        'history': json.loads((run_dir / 'history.json').read_text(encoding='utf-8')),
        'metrics': json.loads((run_dir / 'test_metrics.json').read_text(encoding='utf-8')),
        'rows': rows,
        'train_config': checkpoint['train_config'],
        'best_epoch': checkpoint['best_epoch'],
        'best_val_cer': checkpoint['best_val_cer'],
    }


def group_cer(rows: list[dict]) -> float:
    """CER (%) pe un grup de cuvinte; NaN dacă grupul este gol."""
    if not rows:
        return float('nan')
    return 100 * character_error_rate([r['text'] for r in rows], [r['prediction'] for r in rows])


def fmt(value: float) -> str:
    return '-' if np.isnan(value) else f'{value:.2f}%'


def cer_by_length(rows: list[dict]) -> list[float]:
    return [group_cer([r for r in rows if low <= len(r['text']) <= high]) for low, high in LENGTH_BUCKETS]


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    args = parse_args()
    names = args.names or [Path(r).name for r in args.runs]
    if len(names) != len(args.runs):
        raise ValueError('--names trebuie să aibă câte un nume pentru fiecare rulare din --runs')
    runs = [load_run(r) for r in args.runs]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # aceleași cuvinte de test, în aceeași ordine (val și test nu depind de augmentare)
    reference_ids = [r['word_id'] for r in runs[0]['rows']]
    for name, run in zip(names[1:], runs[1:]):
        if [r['word_id'] for r in run['rows']] != reference_ids:
            raise ValueError(f'Rularea "{name}" a fost testată pe alte cuvinte decât referința')

    lines = ['# Augmentarea generativă: comparație pe setul de test', '',
             f"Set de test: {runs[0]['metrics']['n_words']} cuvinte, {runs[0]['metrics']['n_writers']} autori "
             '(autori nevăzuți la antrenare). Diferențele sunt față de prima rulare.', '',
             '| Rulare | Imagini sintetice | Epoca celui mai bun model | CER val | CER test | WER test | '
             'Cuvinte exacte | Δ CER test |',
             '| --- | --- | --- | --- | --- | --- | --- | --- |']
    base = runs[0]['metrics']
    for name, run in zip(names, runs):
        m, cfg = run['metrics'], run['train_config']
        synthetic = (f"{cfg.get('synthetic_count') or 'toate'} din `{cfg['synthetic_dir']}`"
                     if cfg.get('synthetic_dir') else '-')
        delta = 100 * (m['cer'] - base['cer'])
        lines.append(f"| {name} | {synthetic} | {run['best_epoch']} | {100 * run['best_val_cer']:.2f}% | "
                     f"{100 * m['cer']:.2f}% | {100 * m['wer']:.2f}% | {100 * m['exact_match']:.2f}% | "
                     f"{delta:+.2f} pp |")

    # analiza pe cuvinte: ce s-a îmbunătățit și ce s-a stricat față de referință
    lines += ['', '## Cuvinte recunoscute diferit față de referință', '',
              '| Rulare | greșit → corect | corect → greșit | ambele greșite | ambele corecte |',
              '| --- | --- | --- | --- | --- |']
    base_ok = [r['text'] == r['prediction'] for r in runs[0]['rows']]
    for name, run in zip(names[1:], runs[1:]):
        ok = [r['text'] == r['prediction'] for r in run['rows']]
        counts = [sum(not b and o for b, o in zip(base_ok, ok)), sum(b and not o for b, o in zip(base_ok, ok)),
                  sum(not b and not o for b, o in zip(base_ok, ok)), sum(b and o for b, o in zip(base_ok, ok))]
        lines.append(f'| {name} | ' + ' | '.join(str(c) for c in counts) + ' |')

    # CER pe lungimi de cuvânt
    by_length = [cer_by_length(run['rows']) for run in runs]
    lines += ['', '## CER pe test în funcție de lungimea cuvântului', '',
              '| Rulare | ' + ' | '.join(LENGTH_LABELS) + ' |', '| --- |' + ' --- |' * len(LENGTH_LABELS)]
    for name, values in zip(names, by_length):
        lines.append(f'| {name} | ' + ' | '.join(fmt(v) for v in values) + ' |')

    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.8 / len(runs)
    x = np.arange(len(LENGTH_LABELS))
    for k, (name, values) in enumerate(zip(names, by_length)):
        ax.bar(x + (k - (len(runs) - 1) / 2) * width, values, width, label=name)
    ax.set_xticks(x, LENGTH_LABELS)
    ax.set_xlabel('numărul de caractere al cuvântului')
    ax.set_ylabel('CER pe test (%)')
    ax.set_title('CER pe test în funcție de lungimea cuvântului')
    ax.grid(alpha=0.3, axis='y')
    ax.legend()
    save(fig, out_dir / 'comparison_by_length.png')

    # cuvintele de test care apar / nu apar în textele de antrenare (GAN-ul a scris doar cuvinte din train)
    if args.data_dir:
        from src.dataset import read_words, split_by_writer
        seed = runs[0]['train_config']['seed']
        vocabulary = {s.text for s in split_by_writer(read_words(args.data_dir), seed=seed)['train']}
        groups = {'în vocabularul de train': lambda t: t in vocabulary,
                  'în afara vocabularului': lambda t: t not in vocabulary}
        lines += ['', '## Cuvinte de test din / din afara vocabularului de antrenare', '',
                  '| Rulare | ' + ' | '.join(f'CER {g}' for g in groups) + ' |', '| --- |' + ' --- |' * len(groups)]
        values = []
        for name, run in zip(names, runs):
            row = [group_cer([r for r in run['rows'] if test(r['text'])]) for test in groups.values()]
            values.append(row)
            lines.append(f'| {name} | ' + ' | '.join(fmt(v) for v in row) + ' |')
        counts = [sum(test(r['text']) for r in runs[0]['rows']) for test in groups.values()]
        lines.append(f"\nNumăr de cuvinte de test: {counts[0]} în vocabular, {counts[1]} în afara lui.")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        x = np.arange(len(groups))
        for k, (name, row) in enumerate(zip(names, values)):
            ax.bar(x + (k - (len(runs) - 1) / 2) * width, row, width, label=name)
        ax.set_xticks(x, [f'{g}\n(n={c})' for g, c in zip(groups, counts)])
        ax.set_ylabel('CER pe test (%)')
        ax.set_title('CER pe test: cuvinte văzute / nevăzute la antrenare')
        ax.grid(alpha=0.3, axis='y')
        ax.legend()
        save(fig, out_dir / 'comparison_vocabulary.png')

    # evoluția antrenării
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for k, (name, run) in enumerate(zip(names, runs)):
        h = run['history']
        axes[0].plot(h['epoch'], 100 * np.array(h['val_cer']), 'o-', ms=3, color=f'C{k}', label=name)
        axes[0].axhline(100 * run['metrics']['cer'], color=f'C{k}', ls='--', lw=1,
                        label=f"{name}: CER test {100 * run['metrics']['cer']:.2f}%")
        axes[1].plot(h['epoch'], h['train_loss'], '-', color=f'C{k}', label=f'{name} (train)')
        axes[1].plot(h['epoch'], h['val_loss'], '--', color=f'C{k}', label=f'{name} (validare)')
    axes[0].set_title('CER pe validare (linii întrerupte: CER pe test al celui mai bun model)')
    axes[0].set_ylabel('CER (%)')
    axes[1].set_title('Funcția de cost CTC')
    for ax in axes:
        ax.set_xlabel('epoca')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    save(fig, out_dir / 'comparison_curves.png')

    text = '\n'.join(lines) + '\n'
    (out_dir / 'comparison.md').write_text(text, encoding='utf-8')
    print(text)
    print(f'Tabelul și graficele sunt salvate în {out_dir}')


if __name__ == '__main__':
    main()
