# -*- coding: utf-8 -*-
r"""제출44 kr7: 음역 상위 k 표기 점수 + 소리 모델(chan) 점수로 넓은 창 후보 뽑기(갈래 3) + 문(점수 차 δ). 학습 없음.
쓰는 것: chan.py(패키지 소리 모델, 읽기만), translit.py(표기변환_1030 봉인본), gate_cd.py(제출38·40 과 같은 파일), br2.py(제출40 의 ext_scores·window_rows 만).
갈래 1 = 지금 한글 후보(matcher 그대로)의 1차 점수 s 상위 M 척(+바탕 답) — gate_cd.features 와 같음.
갈래 3 = 총톤수 창(상대 차 ≤ win) 안 배 중 갈래 1 기준 후보(앞 nref)가 아닌 배를, 소리 모델의 '모든 정렬 경로 합' 로그 확률
        (chan.channel_ll 그대로)로 줄 세운 상위 N 척. 그 배의 1차 점수 s 는 br2.ext_scores(matcher 와 같은 특징·가중치, 갈래 1 값 대조)로 계산.
문 점수 u = max(TLk, D). TLk = 변환기 상위 k 표기 중 기록 이름과 가장 닮은 자모 유사도(k=3 이면 지금 문 C 의 t 와 같음), D = gate_cd 의 낱말 집합 점수.
판 = gate_cd.decide 그대로(새 점수 s + λ(u − u_바탕), u 차 ≥ δ, 바탕 답 톤수가 기록과 똑같으면 안 바꿈, 한글 경로·A 규칙 아님일 때만).
외부 모델·인터넷 없음."""
import numpy as np
import translit as T
import chan as CH
import gate_cd as G
import br2

_TLK = {}


def tl_k(cname, k):
    key = (cname, k)
    r = _TLK.get(key)
    if r is None:
        r = T.transliterate(cname or "", topn=k) or [""]
        _TLK[key] = r
    return r


def tl_sims(name, idxs, cat, k):
    """후보마다 (1등 표기 유사도, 상위 3 중 최대, 상위 k 중 최대).
    1등·상위 3 은 gate_cd.full_tl(변환기 topn=3, 지금 문 C 와 같은 목록), 상위 k 는 topn=k 목록과 상위 3 을 합친 것 중 최대."""
    q = CH.clean_hangul(name).replace(" ", "")
    out = np.zeros((len(idxs), 3))
    for r, i in enumerate(idxs):
        nm = cat.names[int(i)]
        s3 = [T.sim(h, q) for h in G.full_tl(nm)]
        sk = [T.sim(h, q) for h in tl_k(nm, k)] if k > 3 else []
        out[r] = (s3[0], max(s3), max(s3 + sk))
    return out


def chan_ll_rows(m, name, rows):
    """chan.channel_ll 을 이름 길이 묶음별로 나눠 계산(한 행의 값은 자기 행만으로 정해지므로 묶어 계산해도 같은 값)."""
    qtok = CH.hangul_tokens(name)[:CH.MAXQ]
    n = len(rows)
    if len(qtok) == 0 or n == 0:
        return np.full(n, -np.inf)
    ce = m.chan_enc
    if hasattr(ce, "_ensure"):  # LazyEncoded: 필요한 행만 인코딩한 뒤 길이만 읽음(take 와 같은 값)
        ce._ensure(np.asarray(rows))
        L = ce.L[rows]
    else:
        L = ce.take(rows).L
    out = np.empty(n)
    edges = [0, 8, 12, 16, 24, 10 ** 6]
    for a, b in zip(edges[:-1], edges[1:]):
        sel = np.flatnonzero((L >= a) & (L < b))
        if len(sel):
            ll, _ = CH.channel_ll(m.chan, qtok, m.chan_enc.take(rows[sel]))
            out[sel] = ll
    return out


def branch3(m, name, g, ig, N, win):
    kl = m._ko_last
    ci = kl[0]
    nref = len(ci) if m._ko_nref_last is None else m._ko_nref_last
    rows = br2.window_rows(m.cat, g, ig, win)
    if len(rows) == 0:
        return np.zeros(0, np.int64)
    rows = rows[~np.isin(rows, ci[:nref])]
    if len(rows) == 0:
        return np.zeros(0, np.int64)
    ll = chan_ll_rows(m, name, rows)
    o = np.argsort(-ll, kind="stable")[:N]
    o = o[np.isfinite(ll[o])]
    return rows[o].astype(np.int64)


def features7(m, name, g, ig, p, M, N, win, k, ko_type, ko_flag, year):
    """predict_index 직후. 한글 경로가 아니면 None. 반환: c, s, t1/t3/tk, cr, cc, ex, n1(갈래 1 개수)."""
    f = G.features(m, name, g, ig, p, M)
    if f is None:
        return None
    ex3 = branch3(m, name, g, ig, N, win) if N > 0 else np.zeros(0, np.int64)
    ex3 = ex3[~np.isin(ex3, f["c"])]
    n1 = len(f["c"])
    c = np.concatenate([f["c"], ex3]).astype(int)
    if len(ex3):
        s2 = br2.ext_scores(m, name, g, ig, ko_type, ko_flag, year, ex3)
        rw = G.rec_words(name)
        dd = [G.d_feats(rw, m.cat.names[int(i)]) for i in ex3]
        cr = np.concatenate([f["cr"], [a for a, _ in dd]])
        cc = np.concatenate([f["cc"], [b for _, b in dd]])
        exm = np.array([any(v is not None and float(v) == float(m.cat.gt[int(i)]) for v in (g, ig)) for i in ex3])
        s = np.concatenate([f["s"], s2])
        ex = np.concatenate([f["ex"], exm])
    else:
        s, cr, cc, ex = f["s"], f["cr"], f["cc"], f["ex"]
    tt = tl_sims(name, c, m.cat, k)
    return dict(p=f["p"], c=c, s=np.asarray(s, float), t1=tt[:, 0], t3=tt[:, 1], tk=tt[:, 2], cr=np.asarray(cr, float),
                cc=np.asarray(cc, float), ex=np.asarray(ex, bool), n1=n1, t_gate=f["t"])


def decide7(f, kk, n3, lam, dlt, mu=0.25):
    """kk: 1·3·k(표기 몇 개), n3: 갈래 3 몇 척 쓸지(앞에서부터)."""
    if f is None:
        return None
    sel = np.arange(min(len(f["c"]), f["n1"] + n3))
    t = f["t1"] if kk == 1 else f["t3"] if kk == 3 else f["tk"]
    fs = dict(p=f["p"], c=f["c"][sel], s=f["s"][sel], t=t[sel], cr=f["cr"][sel], cc=f["cc"][sel], ex=f["ex"][sel])
    return G.decide(fs, "CD", lam, dlt, mu, True)
