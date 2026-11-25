"""第 4 步：从混合录音判断场景，并区分"面对面交谈对象"和"旁人插话"。

- 场景：CED-mini（AudioSet 527 类）在 10 s 窗上打标签，忽略"说话"类标签后，按规则归成场景
  （嘈杂餐厅 / 人声嘈杂 / 街道 / 车内 / 户外有风 / 有背景音乐 / 安静室内 / 一般室内），每窗给出依据标签和概率
- 角色：用佩戴者距离特征（对话者相对佩戴者的电平差）+ 轮流说话的程度，判断每个对话者是交谈对象还是旁人
"""
from __future__ import annotations

import csv

import numpy as np

from ..audio import SR, frame_rms_db

_SPEECHY = {"Speech", "Male speech, man speaking", "Female speech, woman speaking", "Child speech, kid speaking",
            "Conversation", "Narration, monologue", "Speech synthesizer", "Babbling", "Inside, small room",
            "Silence", "Whispering", "Shout", "Yell", "Laughter", "Giggle", "Chuckle, chortle", "Cough",
            "Throat clearing", "Sniff", "Breathing", "Sigh"}
SCENE_RULES = [  # (场景, 任一标签)
    ("嘈杂餐厅", {"Dishes, pots, and pans", "Cutlery, silverware", "Chopping (food)", "Frying (food)",
                  "Restaurant"}),
    ("人声嘈杂", {"Hubbub, speech noise, speech babble", "Chatter", "Crowd", "Cheering", "Children shouting"}),
    ("街道", {"Traffic noise, roadway noise", "Vehicle", "Car", "Bus", "Truck", "Motor vehicle (road)",
              "Vehicle horn, car horn, honking", "Car passing by", "Motorcycle", "Bicycle"}),
    ("车内", {"Inside, motor vehicle", "Engine", "Idling", "Accelerating, revving, vroom"}),
    ("户外有风", {"Wind", "Wind noise (microphone)", "Rustling leaves", "Bird", "Bird vocalization, bird call, song"}),
    ("有背景音乐", {"Music", "Pop music", "Background music", "Musical instrument", "Singing"}),
]


class SceneTagger:
    def __init__(self, model_dir=None, num_threads: int = 4, top_k: int = 10):
        import sherpa_onnx as so

        from . import models
        d = models.path("ced", model_dir)
        cfg = so.AudioTaggingConfig(model=so.AudioTaggingModelConfig(ced=str(d / "model.int8.onnx"),
                                                                     num_threads=num_threads),
                                    labels=str(d / "class_labels_indices.csv"), top_k=top_k)
        self.tagger = so.AudioTagging(cfg)

    def tags(self, y):
        st = self.tagger.create_stream()
        st.accept_waveform(SR, y)
        return [(e.name, float(e.prob)) for e in self.tagger.compute(st)]

    def __call__(self, x: np.ndarray, win: float = 10.0, min_prob: float = 0.3) -> list[dict]:
        floor = np.percentile(frame_rms_db(x), 10)
        out = []
        n = max(1, int(np.ceil(len(x) / (win * SR))))
        for i in range(n):
            a, b = int(i * win * SR), min(len(x), int((i + 1) * win * SR))
            if b - a < SR:
                break
            y = x[a:b]
            tg = self.tags(y)
            bg = [(nm, p) for nm, p in tg if nm not in _SPEECHY]
            scene, conf, why = None, 0.0, []
            for name, keys in SCENE_RULES:
                hit = [(nm, p) for nm, p in bg if nm in keys and p >= min_prob]
                if hit and max(p for _, p in hit) > conf:
                    scene, conf, why = name, max(p for _, p in hit), hit
            wfloor = float(np.percentile(frame_rms_db(y), 10))
            if scene is None:
                scene = "安静室内" if wfloor < -60 else "一般室内"
                conf = float(np.clip((-50 - wfloor) / 20, 0.3, 0.9)) if wfloor < -60 else 0.4
                why = [("底噪 dBFS", round(wfloor, 1))]
            out.append({"start": round(a / SR, 2), "end": round(b / SR, 2), "scene": scene, "conf": round(conf, 2),
                        "evidence": [[nm, round(p, 3)] for nm, p in why],
                        "top_tags": [[nm, round(p, 3)] for nm, p in tg[:5]],
                        "noise_floor_db": round(wfloor, 1)})
        _smooth(out)
        return out


def _smooth(wins):
    """单个窗口的场景与前后都不同、且置信度不高时，跟随前后（避免场景标签抖动）。"""
    for i in range(1, len(wins) - 1):
        a, b, c = wins[i - 1], wins[i], wins[i + 1]
        if a["scene"] == c["scene"] != b["scene"] and b["conf"] < 0.5:
            b["scene_raw"] = b["scene"]
            b["scene"] = a["scene"]


def scene_at(wins, t):
    for w in wins:
        if w["start"] <= t < w["end"]:
            return w
    return wins[-1] if wins else None


def speaker_roles(utts) -> dict:
    """对每个对话者：电平差（距离）+ 与佩戴者轮流说话的比例 → 交谈对象 / 旁人。"""
    wearer = [u for u in utts if u.speaker == "wearer"]
    w_lv = float(np.median([u.level_db for u in wearer])) if wearer else None
    total = {}
    for u in utts:
        total[u.speaker] = total.get(u.speaker, 0.0) + u.dur
    roles = {}
    if wearer:
        roles["wearer"] = {"role": "佩戴者", "conf": 1.0, "evidence": {}}
    partners = [s for s in total if s != "wearer"]
    main = max(partners, key=lambda s: total[s]) if partners else None
    for sp in partners:
        us = [u for u in utts if u.speaker == sp]
        adj = 0
        for i, u in enumerate(utts):
            if u.speaker != sp:
                continue
            nb = [v for v in utts[max(0, i - 1):i + 2] if v is not u]
            if any(v.speaker == "wearer" and (abs(u.start - v.end) <= 2.5 or abs(v.start - u.end) <= 2.5) for v in nb):
                adj += 1
        turn_ratio = adj / len(us)
        gap_db = None if w_lv is None else round(w_lv - float(np.median([u.level_db for u in us])), 1)
        share = total[sp] / max(1e-6, sum(total[s] for s in partners))
        score = 0.5 * turn_ratio + 0.3 * min(1, share * 2) + (0.2 if sp == main else 0)
        if gap_db is not None and gap_db > 32:     # 远处的声音：更像旁人
            score -= 0.15
        role = "交谈对象" if score >= 0.45 else "旁人"
        roles[sp] = {"role": role, "conf": round(float(np.clip(abs(score - 0.45) * 2 + 0.4, 0.4, 0.95)), 2),
                     "evidence": {"turn_taking_ratio": round(turn_ratio, 2), "talk_share": round(share, 2),
                                  "level_below_wearer_db": gap_db, "utterances": len(us)}}
    return roles
