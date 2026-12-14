"""Inferensi AdaBoost (SAMME) + Decision Stump. Port langsung dari src/lib/predict.ts
memakai parameter model dari data/model.json (tidak ada model baru)."""
from __future__ import annotations

import math

BIN_YN = ['Sleep disorder', 'Wake up during night', 'Feel sleepy during day', 'Caffeine consumption',
          'Alcohol consumption', 'Smoking', 'Medical issue', 'Ongoing medication', 'Smart device before bed',
          'Blue-light filter', 'Discomfort Eye-strain', 'Redness in eye', 'Itchiness/Irritation in eye']


def preprocess(m: dict, inp: dict) -> list[float]:
    """clip IQR -> log1p -> Min-Max; Y/N -> 1/0; M/F -> 1/0 (urutan fitur = m['features'])."""
    out = []
    for f in m["features"]:
        v = inp[f]
        if f == "Gender":
            out.append(1.0 if v == "M" else 0.0)
        elif f in BIN_YN:
            out.append(1.0 if v == "Y" else 0.0)
        else:
            c, s = m["clip"][f], m["scaling"][f]
            x = min(max(float(v), c["lower"]), c["upper"])
            out.append((math.log1p(x) - s["log_min"]) / (s["log_max"] - s["log_min"]))
    return out


def predict(m: dict, x: list[float]) -> dict:
    total, vp, vn = 0.0, 0, 0
    contrib: dict[str, float] = {}
    for s in m["stumps"]:
        c = s["left"] if x[s["f"]] <= s["thr"] else s["right"]
        w = (c * s["alpha"]) / m["alpha_sum"]
        total += w
        if c == 1:
            vp += 1
        else:
            vn += 1
        name = m["features"][s["f"]]
        contrib[name] = contrib.get(name, 0.0) + w
    prob_pos = 1 / (1 + math.exp(-2 * total))  # softmax(decision/(K-1)) untuk 2 kelas (sklearn SAMME)
    return dict(
        label=1 if total > 0 else -1, decision=total, prob_pos=prob_pos, prob_neg=1 - prob_pos,
        confidence=max(prob_pos, 1 - prob_pos),
        contributions=sorted(({"feature": k, "score": v} for k, v in contrib.items()), key=lambda d: -abs(d["score"])),
        votes_pos=vp, votes_neg=vn)
