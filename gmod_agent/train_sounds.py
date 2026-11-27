"""`gmod-agent train-sounds`: train the sound recognizer on this machine's game files.

Uses every sound file the game and the server's workshop content provide, labeled by path
(soundlib.categorize; gunshots per weapon). Each training example is a file heard under random
in-game conditions, generated on the GPU: pitch variation, distance low-pass, room echo, a
quieter overlapping sound (what direction separation leaves of other sources), background noise
and random timing. Needs PyTorch (`pip install torch`); a CUDA GPU makes it take minutes.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import soundlib, soundmodel as sm

log = logging.getLogger("gmod_agent.train")


def fine_label(cat: str, det: str) -> str:
    return f"gunshot: {det}" if cat == "gunshot" else cat


def load_clips(root: Path) -> tuple[np.ndarray, list[str]]:
    jobs = [j for it in (soundlib._iter_vpks(root), soundlib._iter_loose(root), soundlib._iter_gmas(root))
            for j in it]
    seen: set[bytes] = set()
    out: list[tuple[np.ndarray, str]] = []

    def work(job):
        rel, reader = job
        try:
            data = reader()
        except Exception:
            return None
        key = hashlib.blake2b(data, digest_size=16).digest()
        if key in seen:
            return None
        seen.add(key)
        try:
            wave = soundlib.decode(data, seconds=sm.SECONDS + 0.2)
        except Exception:
            return None
        if len(wave) < 400 or np.abs(wave).max() < 1e-4:
            return None
        cat, det = soundlib.categorize(rel)
        return sm.fit_length(wave), fine_label(cat, det)

    with ThreadPoolExecutor(8) as pool:
        for res in pool.map(work, jobs):
            if res is not None:
                out.append(res)
    waves = np.stack([w for w, _ in out])
    labels = [lab for _, lab in out]
    return waves, labels


def build_net(n_classes: int):
    import torch
    import torch.nn as nn

    def block(cin, cout, pool=True):
        layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                  nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
        if pool:
            layers.append(nn.MaxPool2d(2))
        return layers

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(*block(1, 32), *block(32, 64), *block(64, 128), *block(128, 160, pool=False))
            self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(320, n_classes))

        def forward(self, mel):
            h = self.body(mel)
            h = h.mean(dim=2)                                  # over frequency
            h = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)  # over time
            return self.head(h)

    return Net()


class Augmenter:
    """In-game listening conditions, applied to a batch of 16 kHz clips on the GPU."""

    def __init__(self, waves, device):
        import torch

        self.torch = torch
        self.waves = waves
        self.device = device
        self.mel = torch.tensor(sm.MEL, device=device)
        self.window = torch.tensor(sm.WINDOW, device=device)
        self.freqs = torch.fft.rfftfreq(sm.SAMPLES * 2, 1 / sm.RATE).to(device)

    def features(self, x):
        torch = self.torch
        frames = x.unfold(1, sm.N_FFT, sm.HOP)[:, : sm.FRAMES] * self.window
        power = torch.fft.rfft(frames, dim=2).abs() ** 2
        mel = torch.log10(power @ self.mel.T + 1e-10).transpose(1, 2)
        mel = torch.maximum(mel - mel.amax(dim=(1, 2), keepdim=True), torch.tensor(sm.FLOOR, device=x.device))
        return (mel / 4.0 + 1.0).unsqueeze(1)

    def __call__(self, idx, other_idx, gen):
        """Features of each clip under random conditions, mixed with a second clip at a random
        level. Returns (features, second_is_audible)."""
        torch = self.torch
        B, L, dev = len(idx), sm.SAMPLES, self.device
        x = self.waves[idx]
        r = lambda *shape: torch.rand(*shape, device=dev, generator=gen)  # noqa: E731
        # pitch: Source varies many sounds by a few percent
        factor = 1 + (r(B) * 0.12 - 0.06)
        grid_x = (torch.arange(L, device=dev)[None] * factor[:, None]) / (L - 1) * 2 - 1
        grid = torch.stack([grid_x, torch.zeros_like(grid_x)], dim=-1)[:, None]
        x = torch.nn.functional.grid_sample(x[:, None, None], grid, align_corners=True, padding_mode="zeros")[:, 0, 0]
        # work in a 2 s buffer so echoes have room
        buf = torch.zeros(B, 2 * L, device=dev)
        buf[:, :L] = x
        X = torch.fft.rfft(buf)
        # distance: low-pass, sometimes
        cutoff = torch.where(r(B) < 0.6, 1200 + r(B) * 7000, torch.full((B,), 1e9, device=dev))
        X = X / torch.sqrt(1 + (self.freqs[None] / cutoff[:, None]) ** 4)
        # room echo: exponentially decaying noise, sometimes
        rt = 0.15 + r(B) * 0.6
        t = torch.arange(L, device=dev)[None] / sm.RATE
        ir = torch.randn(B, L, device=dev, generator=gen) * torch.exp(-6.9 * t / rt[:, None])
        ir = ir / ir.norm(dim=1, keepdim=True) * (r(B)[:, None] * 0.6) * (r(B)[:, None] < 0.6)
        ir[:, 0] += 1.0
        irbuf = torch.zeros(B, 2 * L, device=dev)
        irbuf[:, :L] = ir
        buf = torch.fft.irfft(X * torch.fft.rfft(irbuf), n=2 * L)
        # a second sound at the same time and place: sometimes about as loud (both should be
        # named), sometimes much quieter (leakage from other directions: background, not named)
        other = self.waves[other_idx]
        shift = torch.randint(-L // 4, L // 2, (B,), device=dev, generator=gen)
        pos = torch.arange(L, device=dev)[None] - shift[:, None]          # shift without wrapping
        other = torch.where((pos >= 0) & (pos < L), torch.gather(other, 1, pos.clamp(0, L - 1)), 0.0)
        present = r(B) < 0.5
        level = 10 ** (-(r(B) * 30) / 20) * present                      # 0 .. -30 dB under the main sound
        peak = buf.abs().amax(dim=1).clamp_min(1e-6)
        other = other * (peak * level / other.abs().amax(dim=1).clamp_min(1e-6))[:, None]
        # timing: the pipeline hands over audio starting up to ~150 ms before the onset, and an
        # event may be cut short; applied to both parts so we know what is left of each
        pre = (r(B) * 0.15 * sm.RATE).long()
        keep = (0.3 + r(B) * 0.7) * L
        idx_t = torch.arange(L, device=dev)[None] - pre[:, None]
        valid = (idx_t >= 0) & (torch.arange(L, device=dev)[None] < keep[:, None])
        src = idx_t.clamp(0, L - 1)
        main_part = torch.where(valid, torch.gather(buf[:, :L], 1, src), 0.0)
        other_part = torch.where(valid, torch.gather(other, 1, src), 0.0)
        out = main_part + other_part
        # The second sound must be named if it is within 6 dB of the main sound in the window,
        # must not be if it's over 15 dB under; in between it may be drowned out, so either is fine.
        main_peak = main_part.abs().amax(dim=1).clamp_min(1e-9)
        rel = 20 * torch.log10(other_part.abs().amax(dim=1).clamp_min(1e-9) / main_peak)
        audible = present & (rel > -6)
        unsure = present & (rel <= -6) & (rel > -15)
        # background noise
        snr_db = 10 + r(B) * 35
        noise = torch.randn(B, L, device=dev, generator=gen)
        noise = noise / noise.std(dim=1, keepdim=True) * (out.abs().amax(dim=1) * 10 ** (-snr_db / 20))[:, None]
        return self.features(out + noise), audible, unsure


def train(root: Path, steps: int, batch: int, device: str, seed: int = 0) -> dict:
    import torch

    t0 = time.time()
    waves, labels = load_clips(root)
    # Gunshots get two labels: "gunshot" and the weapon ("gunshot: Deagle"), so a shot is still
    # reported when the weapon is uncertain.
    classes = sorted(set(labels) | {"gunshot"})
    y = np.array([classes.index(lab) for lab in labels])
    parent = np.array([classes.index(lab.split(":")[0]) if lab.startswith("gunshot:") else classes.index(lab)
                       for lab in labels])
    # balanced sampling: categories equally often, then weapons/files within them
    cats = [lab.split(":")[0] for lab in labels]
    by_cat = collections.defaultdict(list)
    for i, c in enumerate(cats):
        by_cat[c].append(i)
    cat_names = sorted(by_cat)
    log.info("%d sounds, %d labels, %d categories, loaded in %.0fs", len(labels), len(classes),
             len(cat_names), time.time() - t0)

    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    rng = np.random.default_rng(seed)
    aug = Augmenter(torch.tensor(waves, device=dev), dev)
    yt = torch.tensor(y, device=dev)
    pt = torch.tensor(parent, device=dev)
    net = build_net(len(classes)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.1)
    lossf = torch.nn.BCEWithLogitsLoss(reduction="none")
    eye = torch.eye(len(classes), device=dev)

    def sample(n):
        picked = rng.integers(0, len(cat_names), n)
        return np.array([rng.choice(by_cat[cat_names[c]]) for c in picked])

    net.train()
    for step in range(1, steps + 1):
        idx = torch.tensor(sample(batch), device=dev)
        other = torch.tensor(sample(batch), device=dev)
        with torch.no_grad():
            x, audible, unsure = aug(idx, other, gen)
            main_t = torch.maximum(eye[yt[idx]], eye[pt[idx]])
            other_t = torch.maximum(eye[yt[other]], eye[pt[other]])
            target = torch.maximum(main_t, other_t * audible[:, None])
            # don't grade the second sound's labels when it may or may not be audible
            weight = 1 - other_t * unsure[:, None] * (1 - main_t)
            target = target * 0.97 + 0.01                      # light label smoothing
        loss = (lossf(net(x), target) * weight).sum() / weight.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 200 == 0 or step == steps:
            log.info("step %d/%d  loss %.3f  (%.0fs)", step, steps, loss.item(), time.time() - t0)

    # quick check on fresh random conditions
    net.eval()
    # measure on fresh random conditions, at several thresholds, and keep the best
    probs, mains, seconds, auds = [], [], [], []
    with torch.no_grad():
        for _ in range(30):
            idx = torch.tensor(sample(256), device=dev)
            other = torch.tensor(sample(256), device=dev)
            x, audible, _unsure = aug(idx, other, gen)
            probs.append(torch.sigmoid(net(x)).cpu())
            mains.append(pt[idx].cpu())
            seconds.append(pt[other].cpu())
            auds.append(audible.cpu())
    P, M, S, A = torch.cat(probs), torch.cat(mains), torch.cat(seconds), torch.cat(auds)
    rows = torch.arange(len(M))
    top = P.argmax(dim=1)
    cat_correct = sum(classes[int(t)].split(":")[0] == classes[int(m)].split(":")[0] for t, m in zip(top, M))
    best = None
    for th in (0.2, 0.25, 0.3, 0.35, 0.4, 0.5):
        hit = P >= th
        main_found = hit[rows, M].float().mean().item()
        two = A & (S != M)
        second_found = hit[rows[two], S[two]].float().mean().item() if two.any() else 0.0
        expected = torch.zeros_like(hit)
        expected[rows, M] = True
        expected[rows[A], S[A]] = True
        extra = (hit & ~expected).sum().item() / len(M)
        log.info("threshold %.2f: main sound named %.1f%%, audible second sound named %.1f%%, "
                 "wrong extra labels %.3f per sound", th, 100 * main_found, 100 * second_found, extra)
        score = main_found + 0.5 * second_found - 2 * extra   # wrong labels cost the most
        if best is None or score > best[0]:
            best = (score, th, main_found, second_found, extra)
    _, DETECT_TH, correct_rate, second_rate, extra_rate = best
    log.info("chosen threshold %.2f; top label in the right category %.1f%%", DETECT_TH, 100 * cat_correct / len(M))
    out_dir = soundlib.data_dir()
    net.cpu()
    dummy = torch.zeros(1, 1, sm.N_MELS, sm.FRAMES)
    torch.onnx.export(net, (dummy,), str(out_dir / sm.MODEL_FILE), input_names=["mel"], output_names=["logits"],
                      dynamic_axes={"mel": {0: "batch"}}, opset_version=17, dynamo=False)
    meta = {"labels": classes, "signature": soundlib._sources_signature(root), "sounds": len(labels),
            "multilabel": True, "threshold": DETECT_TH,
            "main_sound_found": correct_rate, "accuracy_category": cat_correct / len(M),
            "second_sound_found": second_rate, "wrong_extra_labels": extra_rate,
            "trained": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": steps}
    (out_dir / sm.META_FILE).write_text(json.dumps(meta, indent=1))
    sm.convert_onnx(out_dir / sm.MODEL_FILE, out_dir / sm.WEIGHTS_FILE)
    # the numpy version must compute exactly what the network does
    probe = torch.randn(1, 1, sm.N_MELS, sm.FRAMES)
    with torch.no_grad():
        want = net(probe)[0].numpy()
    got = sm.SoundModel.load().logits(probe[0, 0].numpy())
    if not np.allclose(want, got, atol=1e-3):
        raise RuntimeError(f"numpy model differs from the trained one by {np.abs(want - got).max()}")
    log.info("saved %s (%.0fs total)", out_dir / sm.MODEL_FILE, time.time() - t0)
    return meta


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gmod-agent train-sounds",
                                description="Train the sound recognizer on this machine's game files.")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        import torch
    except ImportError:
        raise SystemExit("Training needs PyTorch: .venv/bin/pip install torch (see the README)")
    from .game import find_game_dir

    gd = find_game_dir()
    if gd is None:
        raise SystemExit("Garry's Mod not found")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        log.info("No CUDA GPU: training on the CPU, which takes much longer")
    train(gd.parent, args.steps, args.batch, device)

