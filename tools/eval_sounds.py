"""Measure sound recognition on real game sounds under in-game conditions.

Takes sounds from the game's own files, degrades them like the game does (volume, distance
low-pass, room echo, pitch variation, stereo direction, background noise, an overlapping second
sound), runs them through the live analysis pipeline, and scores the labels.

    .venv/bin/python tools/eval_sounds.py [--n 200] [--seed 1]
"""

import argparse
import collections
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gmod_agent import audio, soundlib  # noqa: E402
from gmod_agent.game import find_game_dir  # noqa: E402

INTERESTING = {"gunshot", "footsteps", "scream", "explosion", "C4 beeping", "reloading",
               "knife", "melee", "body falling", "door", "glass breaking", "impact"}
# the generic model's labels mapped onto the same categories, for the baseline
GENERIC = {"gunshot": "gunshot", "explosion": "explosion", "footsteps": "footsteps", "scream": "scream",
           "pain": "scream", "beeping": "C4 beeping", "alarm": "C4 beeping", "door": "door", "glass": "glass breaking",
           "breaking": "glass breaking", "impact": "impact", "thud": "body falling", "click": "reloading",
           "mechanism": "reloading"}


def degrade(x48, rng):
    x = x48.copy()
    if rng.random() < 0.7:  # pitch variation
        f = rng.uniform(0.96, 1.04)
        x = np.interp(np.arange(0, len(x) - 1, f), np.arange(len(x)), x).astype(np.float32)
    if rng.random() < 0.6:  # distance: low-pass
        cut = rng.uniform(1500, 8000)
        X = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(len(x), 1 / 48000)
        X *= 1 / np.sqrt(1 + (freqs / cut) ** 4)
        x = np.fft.irfft(X, len(x)).astype(np.float32)
    if rng.random() < 0.6:  # room echo
        rt = rng.uniform(0.2, 0.7)
        n = int(48000 * rt)
        ir = rng.normal(0, 1, n) * np.exp(-6.9 * np.arange(n) / n)
        wet = np.convolve(x, ir) / np.sqrt(n) * rng.uniform(0.15, 0.5)  # len(x) + n - 1
        x = np.concatenate([x, np.zeros(n - 1, np.float32)]) + wet.astype(np.float32)
    peak = np.abs(x).max() or 1
    return (x / peak * 10 ** (rng.uniform(-30, -6) / 20)).astype(np.float32)


def pan(sig, az):
    d = math.sin(math.radians(az))
    return np.stack([sig * (1 - d), sig * (1 + d)], 1) * 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-generic", action="store_true", help="skip the generic-model baseline")
    ap.add_argument("--classifier", choices=["library", "model"], default="library",
                    help="library: fingerprint matching; model: the trained network")
    args = ap.parse_args()
    root = find_game_dir().parent
    if args.classifier == "model":
        from gmod_agent.soundmodel import SoundModel
        model = SoundModel.load()
        if model is None:
            raise SystemExit("no trained model: run gmod-agent train-sounds")
        main_classify = model.classify
    else:
        main_classify = soundlib.SoundLibrary.load_or_build(root).classify
    from gmod_agent.speech import Tagger
    tagger = None if args.no_generic else Tagger()

    # pick clips per category, keeping their readers to decode at 48 kHz
    by_cat = collections.defaultdict(list)
    for it in (soundlib._iter_vpks(root), soundlib._iter_gmas(root), soundlib._iter_loose(root)):
        for rel, reader in it:
            cat = soundlib.categorize(rel)
            if cat and cat[0] in INTERESTING:
                by_cat[cat[0]].append((rel, reader, cat))
    rng = np.random.default_rng(args.seed)
    pyr = random.Random(args.seed)
    cats = sorted(by_cat)
    clips = [pyr.choice(by_cat[cats[i % len(cats)]]) for i in range(args.n)]
    ambience = [c for c in by_cat["impact"] + by_cat["footsteps"] + by_cat["door"]]

    results = collections.defaultdict(collections.Counter)
    per_cat = collections.defaultdict(lambda: collections.Counter())
    weapon_ok = weapon_n = 0
    for rel, reader, (cat, det) in clips:
        try:
            x = soundlib.decode(reader(), seconds=2.0)
            x48 = np.interp(np.arange(0, len(x), 1 / 3), np.arange(len(x)), x).astype(np.float32)
        except Exception:
            continue
        if len(x48) < 4800:
            continue
        az = rng.uniform(-80, 80)
        n = 48000 * 3
        mix = np.zeros((n, 2), np.float32)
        noise = rng.normal(0, 10 ** (rng.uniform(-55, -40) / 20), n).astype(np.float32)
        mix += np.stack([noise, noise], 1)
        sig = degrade(x48, rng)[: n - 48000]
        mix[48000:48000 + len(sig)] += pan(sig, az)
        if rng.random() < 0.5:  # another sound from elsewhere
            o = pyr.choice(ambience)
            try:
                y = soundlib.decode(o[1](), 1.5)
                y48 = degrade(np.interp(np.arange(0, len(y), 1 / 3), np.arange(len(y)), y).astype(np.float32), rng)
                off = 48000 + int(rng.uniform(-0.2, 0.3) * 48000)
                az2 = az + rng.choice([-1, 1]) * rng.uniform(40, 90)
                y48 = y48[: n - off]
                mix[off:off + len(y48)] += pan(y48, max(-85, min(85, az2)))
            except Exception:
                pass
        level = rng.uniform(-30, -6)
        sig = sig / (np.abs(sig).max() or 1) * 10 ** (level / 20)
        mix[48000:48000 + len(sig)] = 0
        mix[48000:48000 + len(sig)] += pan(sig, az) + np.stack([noise[48000:48000 + len(sig)]] * 2, 1)
        bucket = "loud (>-18 dB)" if level > -18 else "quiet (<-18 dB)"
        classifiers = [(args.classifier, main_classify)] + ([("generic", tagger.classify)] if tagger else [])
        for name, classify in classifiers:
            got = []
            an = audio.Analyzer(lambda ev, k: k == "classified" and got.append(ev), classify)
            for k in range(0, n, 480):
                an.feed(mix[k:k + 480], arrival=100 + (k + 480) / 48000)
            deadline = time.time() + 2
            while an._cls_queue.unfinished_tasks if hasattr(an._cls_queue, "unfinished_tasks") else False:
                if time.time() > deadline:
                    break
                time.sleep(0.01)
            time.sleep(0.15)
            near = [e for e in got if abs(e.bearing - az) < 20]
            if not near:
                results[name]["missed"] += 1
                results[f"{name} {bucket}"]["missed"] += 1
                per_cat[cat][f"{name} missed"] += 1
                continue
            label = near[0].label
            if name != "generic":
                pred = label.split(" + ")[0].split(":")[0]  # the top-ranked sound
                if cat == "gunshot":
                    weapon_n += 1
                    weapon_ok += f"gunshot: {det}" in label.split(" + ")
            else:
                pred = GENERIC.get(label, label)
            ok = pred == cat
            results[name]["correct" if ok else "wrong"] += 1
            results[f"{name} {bucket}"]["correct" if ok else "wrong"] += 1
            per_cat[cat][f"{name} {'ok' if ok else 'wrong'}"] += 1
    for name, c in results.items():
        total = sum(c.values())
        print(f"{name:24s}: {c['correct']}/{total} correct ({100 * c['correct'] / max(1, total):.0f}%), "
              f"{c['wrong']} wrong, {c['missed']} not detected")
    print(f"weapon identified exactly: {weapon_ok}/{weapon_n}")
    for cat in cats:
        c = per_cat[cat]
        k = args.classifier
        line = f"  {cat:15s} {k} {c[k + ' ok']}/{c[k + ' ok'] + c[k + ' wrong'] + c[k + ' missed']}"
        if tagger:
            line += f"   generic {c['generic ok']}/{c['generic ok'] + c['generic wrong'] + c['generic missed']}"
        print(line)


if __name__ == "__main__":
    main()
