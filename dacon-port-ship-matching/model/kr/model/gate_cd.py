# -*- coding: utf-8 -*-
r"""문 C·D (패키지에 붙이기 쉬운 모양). 학습 없음. translit.py(규칙 변환기)와 chan.clean_hangul 만 쓴다. 외부 모델·인터넷 없음.
쓰는 법(script.py 에서, predict_index 바로 뒤):
    cfg = gate_cd.load_cfg(os.path.join(MODEL, "gate_cd.json"))     # 설정이 어긋나면 ValueError
    p = m.predict_index(...)
    p = gate_cd.apply(m, name, g, ig, p, cfg)                        # 바꿀 조건이 아니면 p 그대로
문 C: 후보 목록 이름 전체를 변환기로 한글로 옮겨, 띄어쓰기 없이 기록 이름과 자모 유사도(t).
문 D: 낱말 집합 비교. 기록 낱말 각각이 목록 이름의 낱말(변환 후보 3개, 글자 이름 읽기, 이어 붙인 낱말 묶음, 머리글자 글자 이름 읽기) 중
      어느 것과 가장 닮았는지의 평균(cov_rec, 순서 무시·빠진 낱말 무시·약칭·붙여쓰기 허용), 목록 낱말 쪽에서 본 평균(cov_cat).
      D = cov_rec − mu·(1 − cov_cat).
판: 1차 점수 s 상위 M 후보(+바탕 답)만. 새 점수 = s + lam·(u − u_바탕), u = t(C) / D(D) / max(t, D)(CD).
    바꾸는 조건 = 새 1등이 바탕 답이 아님, u 차이 ≥ dlt, 바탕 답 목록 톤수가 기록 칸과 똑같지 않음(keep_exact), 한글 경로 답일 때만.
    A 규칙·호출부호 기억이 낸 답, 계산 오류는 모두 바탕 답 그대로."""
import json
import numpy as np
import translit as T
import chan as CH

KEYS = {"version": int, "M": int, "mode": str, "lam": float, "dlt": float, "mu": float, "keep_exact": bool}


def check_cfg(c):
    if not isinstance(c, dict) or set(c) != set(KEYS):
        raise ValueError("gate_cd: keys must be exactly %s" % sorted(KEYS))
    for k, ty in KEYS.items():
        v = c[k]
        if ty is float and isinstance(v, int) and not isinstance(v, bool):
            v = float(v)
            c[k] = v
        if not isinstance(v, ty) or (ty is int and isinstance(v, bool)):
            raise ValueError("gate_cd: %s must be %s" % (k, ty.__name__))
    if c["version"] != 1:
        raise ValueError("gate_cd: version")
    if c["mode"] not in ("off", "C", "D", "CD"):
        raise ValueError("gate_cd: mode")
    if not (1 <= c["M"] <= 50):
        raise ValueError("gate_cd: M")
    if not (0.0 <= c["lam"] <= 100.0 and np.isfinite(c["lam"])):
        raise ValueError("gate_cd: lam")
    if not (0.0 < c["dlt"] <= 1.0):
        raise ValueError("gate_cd: dlt")
    if not (0.0 <= c["mu"] <= 1.0):
        raise ValueError("gate_cd: mu")
    return c


def load_cfg(path):
    with open(path, encoding="utf-8") as f:
        return check_cfg(json.load(f))


_TL = {}
_WD = {}


def full_tl(cname):
    r = _TL.get(cname)
    if r is None:
        r = T.transliterate(cname, topn=3) or [""]
        _TL[cname] = r
    return r


def cat_pseudo(cname):
    """목록 이름 -> (낱말별 후보 목록, 비교용 가짜 낱말 전체)."""
    r = _WD.get(cname)
    if r is not None:
        return r
    ws = T.name_words(cname)
    per = []
    for w in ws:
        c = [h for h, _ in T.word_cands_cached(w)[:3]]
        if len(w) <= 4:
            c.append(T.letters_reading(w))
        per.append([h for h in dict.fromkeys(c) if h])
    pseudo = set(h for c in per for h in c)
    top1 = [c[0] if c else "" for c in per]
    n = len(ws)
    for a in range(n):
        for b in range(a + 2, n + 1):
            pseudo.add("".join(top1[a:b]))
        for b in range(a + 1, min(n, a + 3) + 1):
            pseudo.add("".join(T.letters_reading(w[:1]) for w in ws[a:b]))
    r = (per, [h for h in pseudo if h])
    _WD[cname] = r
    return r


def rec_words(name):
    return [w for w in CH.clean_hangul(name).split() if w]


def d_feats(rw, cname):
    if not rw:
        return 0.0, 0.0
    per, pseudo = cat_pseudo(cname)
    if not pseudo:
        return 0.0, 0.0
    cr = float(np.mean([max(T.sim(r, h) for h in pseudo) for r in rw]))
    pool = rw + ["".join(rw)]
    cc = float(np.mean([max(T.sim(r, h) for r in pool for h in c) for c in per if c])) if any(per) else 0.0
    return cr, cc


def features(m, name, g, ig, p, M):
    """predict_index 직후 호출. 한글 경로가 아니면 None."""
    kl = m._ko_last
    if kl is None or getattr(m, "_a_changed", False):
        return None
    ci, s, _X = kl
    nref = len(ci) if m._ko_nref_last is None else m._ko_nref_last
    top = np.argsort(-s[:nref], kind="stable")[:M]
    if int(p) not in set(int(c) for c in ci[top]):
        kp = np.flatnonzero(ci == int(p))
        if len(kp) == 0:
            return None
        top = np.concatenate([top, kp[:1]])
    q = CH.clean_hangul(name).replace(" ", "")
    rw = rec_words(name)
    names = [m.cat.names[int(ci[j])] for j in top]
    t = np.array([max(T.sim(h, q) for h in full_tl(nm)) for nm in names])
    dd = [d_feats(rw, nm) for nm in names]
    ex = np.array([any(v is not None and float(v) == float(m.cat.gt[int(ci[j])]) for v in (g, ig)) for j in top])
    return dict(p=int(p), c=ci[top].astype(int), s=np.asarray(s[top], float), t=t,
                cr=np.array([a for a, _ in dd]), cc=np.array([b for _, b in dd]), ex=ex)


def decide(f, mode, lam, dlt, mu=0.0, keep_exact=True):
    if f is None or mode == "off":
        return None if f is None else f["p"]
    kb = int(np.flatnonzero(f["c"] == f["p"])[0])
    if keep_exact and f["ex"][kb]:
        return f["p"]
    D = f["cr"] - mu * (1.0 - f["cc"])
    u = f["t"] if mode == "C" else D if mode == "D" else np.maximum(f["t"], D)
    ns = f["s"] + lam * (u - u[kb])
    j = int(np.argmax(ns))
    if j == kb or u[j] - u[kb] < dlt:
        return f["p"]
    return int(f["c"][j])


def apply(m, name, g, ig, p, cfg):
    if cfg["mode"] == "off":
        return p
    try:
        f = features(m, name, g, ig, p, cfg["M"])
        if f is None:
            return p
        r = decide(f, cfg["mode"], cfg["lam"], cfg["dlt"], cfg["mu"], cfg["keep_exact"])
        return p if r is None else int(r)
    except Exception:
        return p
