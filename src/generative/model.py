"""Modelul generativ pentru augmentare: un GAN condiționat pe text, în stilul ScrabbleGAN (Fogel et al., CVPR 2020).

Ideea: un cuvânt scris de mână este o succesiune de litere, deci generatorul construiește imaginea literă cu literă.
Fiecare caracter al textului primește un "petic" de 32 x 16 pixeli; peticele vecine se suprapun prin convoluții, astfel
încât literele se leagă între ele ca în scrisul real. Lățimea imaginii generate este proporțională cu lungimea textului
(16 px pe caracter), deci generatorul poate scrie orice cuvânt, inclusiv cuvinte care nu apar în setul de antrenare.

Trei rețele se antrenează împreună (vezi ``src/generative/train_gan.py``):

1. **Generatorul G(z, text)**: textul (indecșii caracterelor) și un vector de stil ``z ~ N(0, I)`` -> imagine
   ``[B, 1, 32, 16 * L]`` cu valori în [-1, 1] (1 = alb). Același ``z`` cu texte diferite dă același "scris" (aceeași
   grosime, înclinare, mărime a literelor), iar același text cu ``z`` diferite dă scrisuri diferite.
2. **Discriminatorul D(x)**: rețea convoluțională care primește o imagine (reală sau generată) și dă un scor (real /
   fals), calculat din trăsăturile tuturor zonelor imaginii. Forțează imaginile generate să arate ca scrisul real.
3. **Recunoscătorul R(x)**: rețea convoluțională antrenată cu CTC doar pe imagini reale. Generatorul primește și
   gradientul CTC al lui R pe imaginile generate, deci este forțat să scrie textul cerut, nu doar un scris realist.
   R nu are LSTM: astfel citește fiecare literă după forma ei locală, iar G nu poate "păcăli" contextul.

Rulare pentru afișarea arhitecturii (formele tensorilor și numărul de parametri):
    python -m src.generative.model
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

# Dimensiunile imaginilor generate: înălțimea fixă și lățimea unui caracter
GEN_HEIGHT = 32
CHAR_WIDTH = 16
# Lungimea maximă a cuvintelor generate (lățime maximă 16 * 16 = 256 px)
MAX_CHARS = 16
GEN_MAX_WIDTH = CHAR_WIDTH * MAX_CHARS


def sn(module: nn.Module) -> nn.Module:
    """Normalizarea spectrală limitează constanta Lipschitz a stratului; stabilizează antrenarea GAN-ului."""
    return spectral_norm(module)


class ConditionalBatchNorm(nn.Module):
    """BatchNorm fără parametri proprii, cu scalarea și deplasarea calculate din vectorul de stil.

    Fiecare bloc al generatorului primește o bucată diferită din ``z`` (ca în BigGAN), deci stilul influențează imaginea
    la toate rezoluțiile: grosimea trăsăturii, înclinarea, mărimea literelor.
    """

    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(channels, affine=False)
        self.gain = sn(nn.Linear(cond_dim, channels))
        self.bias = sn(nn.Linear(cond_dim, channels))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gain = 1 + self.gain(cond)[:, :, None, None]
        bias = self.bias(cond)[:, :, None, None]
        return self.bn(x) * gain + bias


class GBlock(nn.Module):
    """Bloc rezidual al generatorului: dublează înălțimea și lățimea (upsampling nearest + convoluții 3 x 3)."""

    def __init__(self, in_channels: int, out_channels: int, cond_dim: int):
        super().__init__()
        self.bn1 = ConditionalBatchNorm(in_channels, cond_dim)
        self.conv1 = sn(nn.Conv2d(in_channels, out_channels, 3, padding=1))
        self.bn2 = ConditionalBatchNorm(out_channels, cond_dim)
        self.conv2 = sn(nn.Conv2d(out_channels, out_channels, 3, padding=1))
        self.skip = sn(nn.Conv2d(in_channels, out_channels, 1))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(x, cond))
        h = F.interpolate(h, scale_factor=2, mode='nearest')
        h = self.conv1(h)
        h = self.conv2(F.relu(self.bn2(h, cond)))
        return h + self.skip(F.interpolate(x, scale_factor=2, mode='nearest'))


class Generator(nn.Module):
    """G(z, text): fiecare caracter -> un petic 4 x 2 de trăsături; 3 blocuri x 2 -> 32 x 16 pixeli pe caracter.

    Args:
        num_classes: ``len(charset)`` (caracterele + indexul 0, folosit aici pentru completarea textelor scurte).
        z_dim: dimensiunea vectorului de stil; este împărțit în 4 bucăți egale (intrare + 3 blocuri).
        emb_dim: dimensiunea vectorului învățat pentru fiecare caracter.
        ch: numărul de canale de bază (blocurile au 4 * ch, 2 * ch, ch canale).
    """

    def __init__(self, num_classes: int, z_dim: int = 128, emb_dim: int = 128, ch: int = 64):
        super().__init__()
        assert z_dim % 4 == 0, 'z_dim trebuie să fie multiplu de 4'
        self.config = dict(num_classes=num_classes, z_dim=z_dim, emb_dim=emb_dim, ch=ch)
        self.z_dim, self.chunk = z_dim, z_dim // 4
        self.embedding = nn.Embedding(num_classes, emb_dim, padding_idx=0)  # 0 = după sfârșitul cuvântului
        # Fiecare caracter (+ prima bucată din z) -> un petic [8 * ch, 4, 2]
        self.ch0 = 8 * ch
        self.fc = sn(nn.Linear(emb_dim + self.chunk, self.ch0 * 4 * 2))
        self.blocks = nn.ModuleList([
            GBlock(8 * ch, 4 * ch, self.chunk),   # [4, 2]  -> [8, 4]
            GBlock(4 * ch, 2 * ch, self.chunk),   # [8, 4]  -> [16, 8]
            GBlock(2 * ch, ch, self.chunk),       # [16, 8] -> [32, 16] pentru fiecare caracter
        ])
        self.out = nn.Sequential(nn.BatchNorm2d(ch), nn.ReLU(), sn(nn.Conv2d(ch, 1, 3, padding=1)), nn.Tanh())

    def forward(self, z: torch.Tensor, chars: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """z: [B, z_dim]; chars: [B, L] indecși (0 după sfârșitul cuvântului); lengths: [B].
        Întoarce imagini [B, 1, 32, 16 * L], cu zona de după ultimul caracter completată cu alb (1)."""
        b, length = chars.shape
        z_chunks = z.split(self.chunk, dim=1)
        emb = self.embedding(chars)                                          # [B, L, emb_dim]
        h = torch.cat([emb, z_chunks[0][:, None].expand(-1, length, -1)], dim=2)
        h = self.fc(h).view(b, length, self.ch0, 4, 2)                       # un petic 4 x 2 pentru fiecare caracter
        h = h.permute(0, 2, 3, 1, 4).reshape(b, self.ch0, 4, 2 * length)     # peticele alăturate pe orizontală
        for block, z_chunk in zip(self.blocks, z_chunks[1:]):
            h = block(h, z_chunk)                                            # convoluțiile leagă literele vecine
        img = self.out(h)                                                    # [B, 1, 32, 16 * L]
        # după ultimul caracter: fundal alb, ca la imaginile reale completate (padding)
        columns = torch.arange(img.shape[3], device=img.device)[None, :]
        mask = (columns < CHAR_WIDTH * lengths.to(img.device)[:, None]).float()[:, None, None, :]
        return img * mask + (1 - mask)


class DBlock(nn.Module):
    """Bloc rezidual al discriminatorului: convoluții 3 x 3 și, opțional, înjumătățirea rezoluției.

    Imaginile de cuvinte sunt aproape în întregime fundal (cerneala acoperă ~1-2% din pixeli), de aceea:
    - convoluțiile nu au bias: cu fundalul 0, un bias ar produce aceleași activări pe toată imaginea, mult mai mari decât
      cele produse de trăsăturile scrisului, iar D ar da practic același scor oricărei imagini (în teste, pierderea lui D
      rămânea blocată la 2, adică D nu deosebea deloc imaginile reale de cele generate);
    - activarea este LeakyReLU (panta 0,2), nu ReLU, ca neuronii să nu rămână permanent inactivi;
    - reducerea rezoluției folosește suma pe ferestre 2 x 2, nu media: cu normalizarea spectrală, media ar înjumătăți la
      fiecare bloc semnalul (deja slab) al trăsăturilor de scris.
    """

    def __init__(self, in_channels: int, out_channels: int, downsample: bool = True, first: bool = False):
        super().__init__()
        self.conv1 = sn(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False))
        self.conv2 = sn(nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False))
        self.skip = sn(nn.Conv2d(in_channels, out_channels, 1, bias=False))
        self.downsample, self.first = downsample, first

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x if self.first else F.leaky_relu(x, 0.2)
        h = self.conv2(F.leaky_relu(self.conv1(h), 0.2))
        skip = self.skip(x)
        if self.downsample:  # suma pe ferestre 2 x 2 (= 4 x media)
            h, skip = 4 * F.avg_pool2d(h, 2), 4 * F.avg_pool2d(skip, 2)
        return h + skip


class Discriminator(nn.Module):
    """D(x): [B, 1, 32, W] -> un scor pe imagine [B, 1].

    Imaginea este întâi inversată (fundal 0, cerneală 1), ca zonele albe să nu producă activări și D să se concentreze pe
    trăsăturile scrisului. Trăsăturile tuturor zonelor (2 x W / 16, fiecare acoperind aproximativ un caracter) sunt
    însumate, apoi un strat liniar dă scorul (ca în BigGAN): suma, spre deosebire de medie, păstrează mărimea semnalului,
    pe care normalizarea spectrală și pooling-ul o reduc la fiecare bloc.
    """

    def __init__(self, ch: int = 64):
        super().__init__()
        self.config = dict(ch=ch)
        self.blocks = nn.Sequential(
            DBlock(1, ch, first=True),            # [16, W / 2]
            DBlock(ch, 2 * ch),                   # [8,  W / 4]
            DBlock(2 * ch, 4 * ch),               # [4,  W / 8]
            DBlock(4 * ch, 8 * ch),               # [2,  W / 16]
            DBlock(8 * ch, 8 * ch, downsample=False),
        )
        self.out = sn(nn.Linear(8 * ch, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.blocks((1 - x) / 2), 0.2)  # [B, 8 * ch, 2, W / 16]; fundal 0, cerneală 1
        return self.out(h.sum(dim=(2, 3)))       # [B, 1]


class Recognizer(nn.Module):
    """R(x): recunoscător complet convoluțional pentru imagini de înălțime 32, folosit doar la antrenarea GAN-ului.

    [B, 1, 32, W] -> log-probabilități [W / 4, B, num_classes] (4 pași de timp pentru fiecare caracter generat).
    """

    def __init__(self, num_classes: int, ch: int = 64):
        super().__init__()
        self.config = dict(num_classes=num_classes, ch=ch)

        def block(i, o):
            return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

        self.cnn = nn.Sequential(
            *block(1, ch), nn.MaxPool2d(2),                        # [16, W / 2]
            *block(ch, 2 * ch), nn.MaxPool2d(2),                   # [8,  W / 4]
            *block(2 * ch, 4 * ch), *block(4 * ch, 4 * ch), nn.MaxPool2d((2, 1)),   # [4, W / 4]
            *block(4 * ch, 8 * ch), *block(8 * ch, 8 * ch), nn.MaxPool2d((2, 1)),   # [2, W / 4]
            *block(8 * ch, 8 * ch), nn.MaxPool2d((2, 1)),          # [1, W / 4]
        )
        self.classifier = nn.Conv1d(8 * ch, num_classes, 3, padding=1)  # fiecare pas vede și coloanele vecine

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.cnn(x).squeeze(2)                     # [B, C, T]
        logits = self.classifier(h)                    # [B, num_classes, T]
        return logits.permute(2, 0, 1).log_softmax(2)  # [T, B, num_classes], formatul cerut de nn.CTCLoss


def encode_batch(texts: list[str], charset, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Texte -> (indecși [B, L_max] completați cu 0, lungimi [B]) pentru generator."""
    lengths = torch.tensor([len(t) for t in texts], dtype=torch.long)
    chars = torch.zeros(len(texts), int(lengths.max()), dtype=torch.long)
    for i, text in enumerate(texts):
        chars[i, :len(text)] = torch.tensor(charset.encode(text), dtype=torch.long)
    return chars.to(device), lengths.to(device)


def pad_width(images: torch.Tensor, width: int = GEN_MAX_WIDTH) -> torch.Tensor:
    """Completează imaginile generate cu alb (1) la dreapta, până la lățimea dată (aceeași ca imaginile reale)."""
    return F.pad(images, (0, width - images.shape[3]), value=1.0)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    from src.dataset import Charset

    charset = Charset('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,;:!?\'"-()&#*/+ ')
    # aceleași dimensiuni ca valorile implicite din train_gan.py (--g_ch 64, --d_ch 32, --r_ch 32)
    G, D, R = Generator(len(charset), ch=64), Discriminator(ch=32), Recognizer(len(charset), ch=32)
    chars, lengths = encode_batch(['Hello', 'is'], charset)
    with torch.no_grad():
        fake = G(torch.randn(2, G.z_dim), chars, lengths)
        print(f'Generator:     {count_parameters(G):>11,} parametri | text ["Hello", "is"] -> {list(fake.shape)}')
        fake = pad_width(fake)
        print(f'Discriminator: {count_parameters(D):>11,} parametri | {list(fake.shape)} -> {list(D(fake).shape)}')
        print(f'Recunoscător:  {count_parameters(R):>11,} parametri | {list(fake.shape)} -> {list(R(fake).shape)}')
