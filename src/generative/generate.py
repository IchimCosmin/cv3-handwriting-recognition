"""Generarea imaginilor sintetice de cuvinte cu GAN-ul antrenat (``src/generative/train_gan.py``).

Rulare (din folderul proiectului):
    python -m src.generative.generate --checkpoint checkpoints/gan/last.pt --data_dir data --n 20000

Rezultat, în ``--out_dir`` (implicit ``data/synthetic/gan``, nu este urmărit de git):
- ``images/syn_000000.png``, ... - imaginile generate (grayscale, 32 px înălțime, 16 px pe caracter);
- ``labels.tsv`` - pe fiecare rând: numele fișierului și textul scris în imagine;
- ``info.json`` - parametrii generării (checkpoint, numărul de imagini, lexicul, filtrarea);
- ``samples.png`` - o grilă de exemple, pentru verificare vizuală.

Textele sunt alese din cuvintele setului de TRAIN (``--lexicon train``, cu frecvența lor reală) sau uniform din cuvintele
distincte ale lui (``--lexicon unique``, mai multă diversitate de cuvinte), ori dintr-un fișier text (un cuvânt pe rând).
Cu ``--max_cer``, se păstrează doar imaginile pe care recunoscătorul R al GAN-ului le citește cu un CER cel mult egal
cu pragul (de exemplu ``--max_cer 0`` = doar imaginile citite perfect), adică se elimină imaginile ilizibile.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

from src.dataset import Charset
from src.generative.model import CHAR_WIDTH, MAX_CHARS, Generator, Recognizer, encode_batch, pad_width
from src.generative.train_gan import load_train_words
from src.utils import character_error_rate, ctc_greedy_decode


def parse_args():
    p = argparse.ArgumentParser(description='Generarea imaginilor sintetice de cuvinte cu GAN-ul antrenat')
    p.add_argument('--checkpoint', default='checkpoints/gan/last.pt')
    p.add_argument('--data_dir', default='data')
    p.add_argument('--out_dir', default='data/synthetic/gan')
    p.add_argument('--n', type=int, default=20000, help='numărul de imagini păstrate')
    p.add_argument('--lexicon', default='train', help="'train', 'unique' sau calea unui fișier cu un cuvânt pe rând")
    p.add_argument('--max_cer', type=float, default=None, help='filtrare: CER maxim al lui R pe imagine (implicit fără)')
    p.add_argument('--truncation', type=float, default=None,
                   help='trunchierea lui z (ex. 1.5): stiluri mai "obișnuite", dar mai puțin variate (implicit fără)')
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def build_lexicon(kind: str, data_dir, seed: int, charset: Charset) -> list[str]:
    if kind in ('train', 'unique'):
        words = [s.text for s in load_train_words(data_dir, seed)[0]]
        if kind == 'unique':
            words = sorted(set(words))
    else:
        words = [w.strip() for w in Path(kind).read_text(encoding='utf-8').splitlines() if w.strip()]
    words = [w for w in words if len(w) <= MAX_CHARS and charset.covers(w)]
    if not words:
        raise ValueError('Lexicul nu conține niciun cuvânt utilizabil (cel mult 16 caractere, din alfabetul modelului)')
    return words


def sample_z(n: int, dim: int, truncation: float | None, device) -> torch.Tensor:
    z = torch.randn(n, dim, device=device)
    if truncation is not None:  # valorile din afara intervalului [-t, t] sunt re-eșantionate
        while True:
            outside = z.abs() > truncation
            if not outside.any():
                break
            z[outside] = torch.randn(int(outside.sum()), device=device)
    return z


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    charset = Charset(checkpoint['charset'])
    G = Generator(**checkpoint['g_config']).to(device).eval()
    G.load_state_dict(checkpoint['G_ema'])  # ponderile mediate (EMA) dau imagini mai curate
    R = Recognizer(**checkpoint['r_config']).to(device).eval()
    R.load_state_dict(checkpoint['R'])

    lexicon = build_lexicon(args.lexicon, args.data_dir, checkpoint['train_config']['seed'], charset)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    (out_dir / 'images').mkdir(parents=True, exist_ok=True)
    rows, generated, rejected = [], 0, 0
    progress = tqdm(total=args.n, desc='generare')
    with torch.no_grad():
        while len(rows) < args.n:
            if args.max_cer is not None and generated >= 100 * args.n:
                print(f'Atenție: filtrul a respins prea multe imagini; se opresc după {generated} generate '
                      f'({len(rows)} păstrate). Antrenați GAN-ul mai mult sau măriți --max_cer.')
                break
            texts = rng.choices(lexicon, k=args.batch_size)
            chars, lengths = encode_batch(texts, charset, device)
            images = G(sample_z(len(texts), G.z_dim, args.truncation, device), chars, lengths)
            generated += len(texts)
            if args.max_cer is not None:
                predictions = ctc_greedy_decode(R(pad_width(images)), charset)
                keep = [character_error_rate([t], [p]) <= args.max_cer for t, p in zip(texts, predictions)]
            else:
                keep = [True] * len(texts)
            pixels = ((images.clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
            for i, (text, ok) in enumerate(zip(texts, keep)):
                if not ok:
                    rejected += 1
                    continue
                if len(rows) >= args.n:
                    break
                name = f'syn_{len(rows):06d}.png'
                Image.fromarray(pixels[i, 0, :, :CHAR_WIDTH * len(text)]).save(out_dir / 'images' / name)
                rows.append((name, text))
                progress.update(1)
    progress.close()

    with open(out_dir / 'labels.tsv', 'w', encoding='utf-8') as f:
        for name, text in rows:
            f.write(f'{name}\t{text}\n')
    info = {'checkpoint': str(args.checkpoint), 'gan_iter': checkpoint['iter'], 'n': len(rows), 'generated': generated,
            'rejected_by_filter': rejected, 'lexicon': args.lexicon, 'lexicon_size': len(set(lexicon)),
            'max_cer': args.max_cer, 'truncation': args.truncation, 'seed': args.seed}
    (out_dir / 'info.json').write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding='utf-8')

    # grilă de exemple pentru verificare vizuală
    shown = rows[:40]
    fig, axes = plt.subplots(10, 4, figsize=(12, 9))
    for ax in axes.flat:
        ax.axis('off')
    for ax, (name, text) in zip(axes.flat, shown):
        ax.imshow(np.asarray(Image.open(out_dir / 'images' / name)), cmap='gray', vmin=0, vmax=255)
        ax.set_title(text, fontsize=8)
    fig.suptitle(f'Imagini generate (GAN, iterația {checkpoint["iter"]})')
    fig.tight_layout()
    fig.savefig(out_dir / 'samples.png', dpi=110)
    plt.close(fig)

    kept = f', respinse de filtru: {rejected} din {generated}' if args.max_cer is not None else ''
    print(f'{len(rows)} imagini salvate în {out_dir}{kept}. Antrenarea cu augmentare: '
          f'python -m src.train --data_dir {args.data_dir} --synthetic_dir {out_dir} --run_dir checkpoints/crnn_{out_dir.name}')


if __name__ == '__main__':
    main()
