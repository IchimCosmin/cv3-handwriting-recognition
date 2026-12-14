"""Antrenarea GAN-ului condiționat pe text (generator, discriminator și recunoscător auxiliar), doar pe setul de TRAIN.

Rulare (din folderul proiectului):
    python -m src.generative.train_gan --data_dir data --iters 60000
Reluarea unei antrenări întrerupte:
    python -m src.generative.train_gan --data_dir data --iters 60000 --resume auto

La fiecare iterație:
1. **D** (discriminatorul) învață să deosebească imaginile reale de cele generate (pierdere *hinge*);
2. **R** (recunoscătorul) învață să citească imaginile reale (CTC); nu vede niciodată imagini generate la antrenare;
3. **G** (generatorul) primește două semnale: să păcălească D (imagini realiste) și ca R să citească textul cerut
   (imagini lizibile, cu textul corect). Cele două gradienți au mărimi foarte diferite, așa că gradientul CTC este
   rescalat la aceeași deviație standard ca gradientul adversarial, înmulțită cu ``--alpha`` (ca în ScrabbleGAN).

Se folosesc doar cuvintele autorilor din TRAIN (aceeași împărțire pe autori, cu același seed, ca la CRNN), deci
imaginile generate nu conțin informații din val sau test.

Fișierele rulării (în ``--run_dir``, implicit ``checkpoints/gan``):
- ``last.pt`` - checkpoint-ul (G, D, R, G cu medie exponențială a ponderilor, optimizatoare, iterația, starea RNG);
- ``history.json``, ``gan_curves.png`` - pierderile și calitatea (CER-ul lui R pe imagini generate) pe iterații;
- ``samples/iter_XXXXXX.png`` - aceleași texte și aceleași stiluri, generate pe parcursul antrenării.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from src.dataset import Charset, IAMWords, ResizePad, collate_ctc, read_words, split_by_writer
from src.generative.model import (GEN_HEIGHT, GEN_MAX_WIDTH, MAX_CHARS, Discriminator, Generator, Recognizer,
                                  count_parameters, encode_batch, pad_width)
from src.utils import character_error_rate, ctc_greedy_decode, get_rng_state, set_rng_state, set_seed

# Texte fixe pentru imaginile de control salvate pe parcursul antrenării (inclusiv cuvinte rare sau inexistente în IAM)
SAMPLE_TEXTS = ['the', 'Hello', 'world', 'recognition', 'handwriting', 'GAN', 'quick', 'brown', 'fox', '1984',
                'Bucharest', 'model', 'and', 'Computer', 'vision', 'jumps']


def parse_args():
    p = argparse.ArgumentParser(description='Antrenarea GAN-ului condiționat pe text (ScrabbleGAN) pe IAM words')
    p.add_argument('--data_dir', default='data')
    p.add_argument('--run_dir', default='checkpoints/gan')
    p.add_argument('--iters', type=int, default=60000, help='numărul total de iterații (inclusiv cele făcute la reluare)')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr_g', type=float, default=2e-4)
    p.add_argument('--lr_d', type=float, default=2e-4)
    p.add_argument('--lr_r', type=float, default=2e-4)
    p.add_argument('--alpha', type=float, default=1.0, help='ponderea gradientului CTC (de la R) față de cel adversarial')
    p.add_argument('--z_dim', type=int, default=128)
    p.add_argument('--g_ch', type=int, default=64, help='numărul de canale de bază al generatorului')
    p.add_argument('--d_ch', type=int, default=32, help='numărul de canale de bază al discriminatorului')
    p.add_argument('--r_ch', type=int, default=32, help='numărul de canale de bază al recunoscătorului')
    p.add_argument('--no_amp', action='store_true',
                   help='dezactivează precizia mixtă bfloat16 (folosită automat pe GPU-urile care o suportă, ex. RTX 30/40/50)')
    p.add_argument('--ema', type=float, default=0.999, help='media exponențială a ponderilor lui G (folosită la generare)')
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42, help='același seed ca la CRNN, pentru aceeași împărțire pe autori')
    p.add_argument('--log_every', type=int, default=100, help='afișarea vitezei la fiecare N iterații')
    p.add_argument('--sample_every', type=int, default=1000)
    p.add_argument('--save_every', type=int, default=2000)
    p.add_argument('--resume', default=None, help="checkpoint de la care se reia ('auto' = <run_dir>/last.pt)")
    return p.parse_args()


def gan_transform():
    """Imaginile reale pentru GAN: 32 px înălțime (lățimea cel mult 256 px), valori în [-1, 1], cu 1 = alb."""
    return transforms.Compose([ResizePad(GEN_HEIGHT, GEN_MAX_WIDTH), transforms.ToTensor(),
                               transforms.Normalize([0.5], [0.5])])


def load_train_words(data_dir, seed: int):
    """Cuvintele din TRAIN (aceeași împărțire pe autori ca la CRNN), cu cel mult MAX_CHARS caractere."""
    splits = split_by_writer(read_words(data_dir), seed=seed)
    charset = Charset.from_samples(splits['train'])  # același alfabet ca CRNN-ul
    train = [s for s in splits['train'] if len(s.text) <= MAX_CHARS]
    return train, charset


def infinite(loader):
    while True:
        yield from loader


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.lerp_(p, 1 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


def ctc(criterion, log_probs, texts, charset):
    targets = torch.cat([torch.tensor(charset.encode(t), dtype=torch.long) for t in texts])
    target_lengths = torch.tensor([len(t) for t in texts], dtype=torch.long)
    input_lengths = torch.full((log_probs.shape[1],), log_probs.shape[0], dtype=torch.long)
    return criterion(log_probs.float(), targets, input_lengths, target_lengths)


def save_grid(images: torch.Tensor, texts: list[str], path, title: str = ''):
    """Grilă: un rând pentru fiecare stil (z), aceleași texte pe coloane."""
    n_styles, n_texts = images.shape[0] // len(texts), len(texts)
    fig, axes = plt.subplots(n_styles, n_texts, figsize=(1.6 * n_texts, 0.55 * n_styles + 0.5), squeeze=False)
    for i, ax in enumerate(axes.flat):
        img = images[i, 0].cpu().numpy()
        width = 16 * len(texts[i % n_texts])
        ax.imshow((img[:, :width] + 1) / 2, cmap='gray', vmin=0, vmax=1)
        ax.axis('off')
        if i < n_texts:
            ax.set_title(texts[i], fontsize=7)
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_gan_history(history: dict, path):
    it = history['iter']
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot(it, history['loss_d'], label='D (hinge)')
    axes[0].plot(it, history['loss_g_adv'], label='G adversarial')
    axes[0].set_title('Pierderile adversariale')
    axes[1].plot(it, history['loss_r_real'], label='R pe imagini reale')
    axes[1].plot(it, history['loss_g_ctc'], label='R pe imagini generate')
    axes[1].set_title('CTC (recunoscătorul R)')
    axes[1].set_yscale('log')
    axes[2].plot(it, 100 * np.array(history['cer_fake']), 'o-', ms=3, label='CER pe imagini generate (G-EMA)')
    axes[2].plot(it, 100 * np.array(history['cer_real']), 'o-', ms=3, label='CER pe imagini reale (train)')
    axes[2].set_title('CER-ul lui R: cât de lizibile sunt imaginile')
    axes[2].set_ylabel('%')
    for ax in axes:
        ax.set_xlabel('iterația')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    resume_path = run_dir / 'last.pt' if args.resume == 'auto' else (Path(args.resume) if args.resume else None)
    checkpoint = torch.load(resume_path, map_location='cpu', weights_only=False) if resume_path else None
    if checkpoint is not None:
        args.seed = checkpoint['train_config']['seed']
    set_seed(args.seed)

    train_samples, charset = load_train_words(args.data_dir, args.seed)
    dataset = IAMWords(train_samples, charset, gan_transform())
    lexicon = [s.text for s in dataset.samples]  # textele generate au aceeași distribuție ca ale cuvintelor reale
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.num_workers,
                        collate_fn=collate_ctc, pin_memory=device.type == 'cuda', persistent_workers=args.num_workers > 0)
    batches = infinite(loader)

    G = Generator(len(charset), z_dim=args.z_dim, ch=args.g_ch).to(device)
    D = Discriminator(ch=args.d_ch).to(device)
    R = Recognizer(len(charset), ch=args.r_ch).to(device)
    # bfloat16 are aceeași plajă de valori ca float32, deci nu are nevoie de GradScaler (spre deosebire de float16)
    use_amp = (device.type == 'cuda' and not args.no_amp
               and torch.cuda.is_bf16_supported(including_emulation=False))

    def autocast():
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp)
    G_ema = copy.deepcopy(G).eval()
    for p in G_ema.parameters():
        p.requires_grad_(False)
    # Adam cu beta1 = 0 (ca în BigGAN / ScrabbleGAN): momentul de ordinul 1 face antrenarea adversarială instabilă
    opt_g = torch.optim.Adam(G.parameters(), lr=args.lr_g, betas=(0.0, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=args.lr_d, betas=(0.0, 0.999))
    opt_r = torch.optim.Adam(R.parameters(), lr=args.lr_r, betas=(0.0, 0.999))
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)

    history = {k: [] for k in ['iter', 'loss_d', 'loss_g_adv', 'loss_g_ctc', 'loss_r_real', 'cer_fake', 'cer_real',
                               'seconds']}
    start_iter = 1
    if checkpoint is not None:
        if checkpoint['charset'] != charset.chars:
            raise ValueError('Alfabetul din checkpoint diferă de cel al datelor curente')
        for module, key in [(G, 'G'), (D, 'D'), (R, 'R'), (G_ema, 'G_ema')]:
            module.load_state_dict(checkpoint[key])
        for opt, key in [(opt_g, 'opt_g'), (opt_d, 'opt_d'), (opt_r, 'opt_r')]:
            opt.load_state_dict(checkpoint[key])
        set_rng_state(checkpoint['rng_state'])
        history, start_iter = checkpoint['history'], checkpoint['iter'] + 1
        print(f"Reluare din {resume_path}: iterația {checkpoint['iter']} terminată")

    # Stiluri și texte fixe pentru imaginile de control (aceleași la fiecare salvare)
    fixed_texts = [t for t in SAMPLE_TEXTS if charset.covers(t)][:12]
    fixed_z = torch.randn(4, args.z_dim, generator=torch.Generator().manual_seed(0)).to(device)
    fixed_chars, fixed_lengths = encode_batch(fixed_texts * 4, charset, device)
    fixed_z = fixed_z.repeat_interleave(len(fixed_texts), dim=0)

    print(f'Dispozitiv: {device}' + (f' ({torch.cuda.get_device_name(0)}), precizie mixtă bfloat16: {use_amp}'
                                     if device.type == 'cuda' else ''), flush=True)
    print(f'Cuvinte de antrenare: {len(dataset)} (autorii din train, cel mult {MAX_CHARS} caractere); '
          f'alfabet {len(charset.chars)} caractere')
    print(f'G: {count_parameters(G):,} | D: {count_parameters(D):,} | R: {count_parameters(R):,} parametri; '
          f'iterațiile {start_iter}-{args.iters}', flush=True)

    running = {k: [] for k in ['loss_d', 'loss_g_adv', 'loss_g_ctc', 'loss_r_real']}
    start = log_start = time.time()
    rng = random.Random(args.seed + start_iter)
    try:
        for it in range(start_iter, args.iters + 1):
            real, targets, target_lengths, real_texts = next(batches)
            real = real.to(device, non_blocking=True)
            b = real.shape[0]
            fake_texts = rng.choices(lexicon, k=b)
            chars, lengths = encode_batch(fake_texts, charset, device)

            # 1. Discriminatorul: hinge loss, reale -> scor > 1, generate -> scor < -1
            with torch.no_grad(), autocast():
                fake = pad_width(G(torch.randn(b, args.z_dim, device=device), chars, lengths))
            with autocast():
                d_real, d_fake = D(real), D(fake)
            loss_d = F.relu(1 - d_real.float()).mean() + F.relu(1 + d_fake.float()).mean()
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()

            # 2. Recunoscătorul: CTC doar pe imagini reale
            R.train()
            with autocast():
                log_probs = R(real)
            loss_r = ctc(criterion, log_probs, real_texts, charset)
            opt_r.zero_grad(set_to_none=True)
            loss_r.backward()
            opt_r.step()

            # 3. Generatorul: imagini realiste (D) și lizibile, cu textul cerut (R)
            R.eval()  # statisticile BatchNorm ale lui R rămân cele ale imaginilor reale
            for p in list(D.parameters()) + list(R.parameters()):
                p.requires_grad_(False)
            with autocast():
                fake = pad_width(G(torch.randn(b, args.z_dim, device=device), chars, lengths))
                d_gen, log_probs = D(fake), R(fake)
            loss_adv = -d_gen.float().mean()
            loss_ctc = ctc(criterion, log_probs, fake_texts, charset)
            # echilibrarea gradienților: gradientul CTC adus la mărimea celui adversarial (înmulțit cu alpha)
            grad_adv = torch.autograd.grad(loss_adv, fake, retain_graph=True)[0]
            grad_ctc = torch.autograd.grad(loss_ctc, fake, retain_graph=True)[0]
            scale = (args.alpha * grad_adv.float().std() / (grad_ctc.float().std() + 1e-8)).detach()
            loss_g = loss_adv + scale * loss_ctc
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()
            for p in list(D.parameters()) + list(R.parameters()):
                p.requires_grad_(True)
            update_ema(G_ema, G, args.ema)

            for key, value in [('loss_d', loss_d), ('loss_g_adv', loss_adv), ('loss_g_ctc', loss_ctc),
                               ('loss_r_real', loss_r)]:
                if torch.isfinite(value):
                    running[key].append(value.item())

            if it % args.log_every == 0:
                speed = args.log_every / (time.time() - log_start)
                log_start = time.time()
                print(f'  iterația {it}/{args.iters} | {speed:.2f} it/s | D {loss_d.item():.3f} | '
                      f'G adv {loss_adv.item():.3f} | G CTC {loss_ctc.item():.3f} | R CTC {loss_r.item():.3f} | '
                      f'rămas ~{(args.iters - it) / speed / 60:.0f} min', flush=True)

            if it % args.sample_every == 0 or it == args.iters:
                # calitatea: cât de bine citește R imaginile generate de G-EMA (și, ca referință, imaginile reale)
                with torch.no_grad():
                    eval_texts = rng.choices(lexicon, k=256)
                    c, l = encode_batch(eval_texts, charset, device)
                    generated = pad_width(G_ema(torch.randn(256, args.z_dim, device=device), c, l))
                    cer_fake = character_error_rate(eval_texts, ctc_greedy_decode(R(generated), charset))
                    cer_real = character_error_rate(real_texts, ctc_greedy_decode(R(real), charset))
                    save_grid(G_ema(fixed_z, fixed_chars, fixed_lengths), fixed_texts,
                              run_dir / 'samples' / f'iter_{it:06d}.png', title=f'iterația {it} (G-EMA)')
                history['iter'].append(it)
                for key in running:
                    history[key].append(float(np.mean(running[key])) if running[key] else float('nan'))
                    running[key] = []
                history['cer_fake'].append(cer_fake)
                history['cer_real'].append(cer_real)
                history['seconds'].append(time.time() - start)
                start = time.time()
                plot_gan_history(history, run_dir / 'gan_curves.png')
                (run_dir / 'history.json').write_text(json.dumps(history, indent=1), encoding='utf-8')
                print(f"iterația {it:6d} | D {history['loss_d'][-1]:.3f} | G adv {history['loss_g_adv'][-1]:.3f} | "
                      f"G CTC {history['loss_g_ctc'][-1]:.3f} | R CTC real {history['loss_r_real'][-1]:.3f} | "
                      f'CER R generate {100 * cer_fake:5.1f}% / reale {100 * cer_real:5.1f}% | '
                      f"{history['seconds'][-1]:.0f} s", flush=True)

            if it % args.save_every == 0 or it == args.iters:
                state = {
                    'iter': it, 'G': G.state_dict(), 'D': D.state_dict(), 'R': R.state_dict(),
                    'G_ema': G_ema.state_dict(), 'opt_g': opt_g.state_dict(), 'opt_d': opt_d.state_dict(),
                    'opt_r': opt_r.state_dict(), 'rng_state': get_rng_state(), 'history': history,
                    'g_config': G.config, 'r_config': R.config, 'd_config': D.config,
                    'train_config': vars(args).copy(), 'charset': charset.chars,
                }
                tmp = run_dir / 'last.pt.tmp'
                torch.save(state, tmp)
                os.replace(tmp, run_dir / 'last.pt')
    except KeyboardInterrupt:
        print(f"\nAntrenare întreruptă. Reluați cu --resume auto (de la ultimul checkpoint din {run_dir / 'last.pt'}).")
        return

    print(f"\nGata. Generarea imaginilor: python -m src.generative.generate --checkpoint {run_dir / 'last.pt'} "
          f'--data_dir {args.data_dir} --n 20000')


if __name__ == '__main__':  # necesar pe Windows când num_workers > 0
    main()
