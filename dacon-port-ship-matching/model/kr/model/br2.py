# -*- coding: utf-8 -*-
r"""제출40 두 번째 갈래 후보(kr5). 학습 없음. translit.py·gate_cd.py(봉인 그대로)·matcher 의 함수만 쓴다. 외부 모델·인터넷 없음.
갈래 1 = 지금 한글 후보(총톤수 창 ±20% 안 소리 거리 1차 점수 상위 K, matcher 그대로).
갈래 2 = 총톤수 창(상대 차 rel <= win) 안에서, 목록 이름을 규칙 변환기로 한글로 옮긴 '가짜 낱말'의 음절 1·2글자 조각이 기록 이름과
         얼마나 겹치는지(idf 합)로 앞 P 척을 고르고, 그중 gate_cd 와 같은 u = max(C, D) 상위 N 척(갈래 1 후보 앞 nref 개는 뺌).
갈래 2 배의 1차 점수 s 는 matcher 의 한글 특징을 같은 식으로 계산해 같은 가중치로 매긴다(갈래 1 부분이 원래 값과 똑같은지 매번 확인, 다르면 그 줄은 갈래 2 없음).
문: gate_cd.decide 를 그대로 씀(상위 M + 바탕 답 + 갈래 2 N 척).
"""
import numpy as np
import unicodedata
import matcher as mt
import tailnum
import chan as CH
import translit as T
import gate_cd as G


def _feats_of(strings):
    out = set()
    for h in strings:
        h = "".join(ch for ch in h if "가" <= ch <= "힣")
        for i in range(len(h)):
            out.add(h[i])
            if i + 1 < len(h):
                out.add(h[i:i + 2])
    return out


class Index:
    """목록 전체의 가짜 낱말 음절 조각 역색인(목록 이름만 씀, 줄과 무관)."""

    def __init__(self, cat):
        self.cat = cat
        fid = {}
        post = {}
        n = len(cat.names)
        for i in range(n):
            nm = cat.names[i] or ""
            try:
                _per, pseudo = G.cat_pseudo(nm)
            except Exception:
                pseudo = []
            for f in _feats_of(pseudo):
                k = fid.get(f)
                if k is None:
                    k = fid[f] = len(fid)
                    post[k] = []
                post[k].append(i)
        self.fid = fid
        self.post = {k: np.asarray(v, dtype=np.int64) for k, v in post.items()}
        self.idf = {k: float(np.log((n + 1.0) / (len(v) + 1.0))) for k, v in self.post.items()}
        self.n = n

    def scores(self, name):
        q = CH.clean_hangul(name)
        ws = [w for w in q.split() if w]
        fs = _feats_of(ws + ["".join(ws)])
        sc = np.zeros(self.n)
        for f in fs:
            k = self.fid.get(f)
            if k is not None:
                sc[self.post[k]] += self.idf[k]
        return sc


def window_rows(cat, g, ig, win):
    vals = [v for v in (g, ig) if v is not None]
    lo, hi = min(vals) / (1.0 + win), max(vals) / (1.0 - win)
    a = int(np.searchsorted(cat.sorted_gt, lo, "left"))
    b = int(np.searchsorted(cat.sorted_gt, hi, "right"))
    return cat.order[a:b]


def u_of(name, idxs, cat):
    q = CH.clean_hangul(name).replace(" ", "")
    rw = G.rec_words(name)
    names = [cat.names[int(i)] for i in idxs]
    t = np.array([max(T.sim(h, q) for h in G.full_tl(nm)) for nm in names]) if len(names) else np.zeros(0)
    dd = [G.d_feats(rw, nm) for nm in names]
    cr = np.array([a for a, _ in dd]) if dd else np.zeros(0)
    cc = np.array([b for _, b in dd]) if dd else np.zeros(0)
    return t, cr, cc


def branch2(m, IX, name, g, ig, N, win, P, mu):
    """갈래 2 후보(목록 번호, u 내림차순) 와 그 t·cr·cc. 갈래 1 앞 nref 후보는 뺌."""
    kl = m._ko_last
    ci = kl[0]
    nref = len(ci) if m._ko_nref_last is None else m._ko_nref_last
    e = (np.zeros(0, np.int64), np.zeros(0), np.zeros(0), np.zeros(0))
    rows = window_rows(m.cat, g, ig, win)
    if len(rows) == 0:
        return e
    rows = rows[~np.isin(rows, ci[:nref])]
    sc = IX.scores(name)[rows]
    ok = sc > 0
    rows, sc = rows[ok], sc[ok]
    if len(rows) == 0:
        return e
    o = np.argsort(-sc, kind="stable")[:P]
    rows = rows[o]
    t, cr, cc = u_of(name, rows, m.cat)
    u = np.maximum(t, cr - mu * (1.0 - cc))
    o = np.argsort(-u, kind="stable")[:N]
    return rows[o].astype(np.int64), t[o], cr[o], cc[o]


def base_cols(cat, name, g, ig, win_main, ci, nref):
    """matcher.hangul_features 의 38열을 후보 ci(앞 nref = 기준 후보) 에 대해 계산. 창 통계는 원래 창(win_main) 것.
    창 안 배는 원래와 같은 값, 창 밖 배는 순위를 창 값 기준 searchsorted 로 잼."""
    vals = [v for v in (g, ig) if v is not None]
    qi = mt.hangul_info(name)
    q = qi["key"][:40]
    qdstr = "|".join(qi["digits"])
    cands = window_rows(cat, g, ig, win_main)
    n = len(cands)
    cat.ensure_keys(cands)
    d = mt._two_key_distance(q, cat, cands, cat.mat1, cat.len1, cat.mat2, cat.len2, cat.has2)
    cg = cat.gt[cands]

    def relf(cgv):
        ri = np.abs(ig - cgv) / cgv if ig else np.full(len(cgv), 2.0)
        rd = np.abs(g - cgv) / cgv if g else np.full(len(cgv), 2.0)
        return ri, rd, np.minimum(ri, rd)
    rel_i, rel_d, rel = relf(cg)
    exact = np.zeros(n, dtype=bool)
    for v in vals:
        exact |= (cg == v)
    qid = cat.dstr_id.get(qdstr, -1)
    dig_q = float(bool(qdstr))
    qlen = len(q)
    d_rank = mt._rank(d)
    rel_rank = mt._rank(rel)
    dmin, rmin = d.min(), rel.min()
    n_exact, n_dzero = float(exact.sum()), float((d < 1e-9).sum())
    pos = {int(c): k for k, c in enumerate(cands.tolist())}
    ds, rs = np.sort(d, kind="stable"), np.sort(rel, kind="stable")
    t_ = len(ci)
    cat.ensure_keys(ci)
    dd = np.empty(t_)
    dr = np.empty(t_)
    rr = np.empty(t_)
    out = [j for j in range(t_) if int(ci[j]) not in pos]
    inn = [j for j in range(t_) if int(ci[j]) in pos]
    if inn:
        pj = np.array([pos[int(ci[j])] for j in inn])
        dd[inn] = d[pj]
        dr[inn] = d_rank[pj]
        rr[inn] = rel_rank[pj]
    if out:
        oc = ci[out]
        do = mt._two_key_distance(q, cat, oc, cat.mat1, cat.len1, cat.mat2, cat.len2, cat.has2)
        dd[out] = do
        dr[out] = np.searchsorted(ds, do, "left")
        _a, _b, ro = relf(cat.gt[oc])
        rr[out] = np.searchsorted(rs, ro, "left")
    cgc = cat.gt[ci]
    ri_c, rd_c, rel_c = relf(cgc)
    ex_c = np.zeros(t_, dtype=bool)
    for v in vals:
        ex_c |= (cgc == v)
    dig_eq = cat.dig_ids[ci] == qid
    dig_c = (cat.dig_ids[ci] != cat.empty_id).astype(float)
    dn = dd / (qlen + 1.0)
    s1 = dn + 2 * rel_c - 0.2 * ex_c + 0.15 * (~dig_eq)
    qcv = qi["cv"][:64]
    cat.ensure_cv(ci)
    dcv = mt._two_key_distance(qcv, cat, ci, cat.cmat1, cat.clen1, cat.cmat2, cat.clen2, cat.has2)
    dcv_rank = mt._ref_rank(dcv, nref)
    X = np.column_stack([
        dd, dn, dd - dmin, np.log1p(dr), (dd < 1e-9).astype(float),
        np.full(t_, qlen), cat.len1[ci], cat.len1[ci] - qlen,
        (cat.first1[ci] == (mt.CIDX[q[0]] if q else -2)).astype(float), (cat.last1[ci] == (mt.CIDX[q[-1]] if q else -2)).astype(float),
        np.full(t_, qi["syl"]), cat.syl_en[ci], qi["syl"] - cat.syl_en[ci],
        np.full(t_, qi["nwords"]), cat.nw_en[ci], qi["nwords"] - cat.nw_en[ci],
        dig_eq.astype(float), np.full(t_, dig_q), dig_c,
        ((dig_c > 0) & (dig_q == 0)).astype(float), ((dig_c == 0) & (dig_q > 0)).astype(float),
        ((dig_c > 0) & (dig_q > 0) & (~dig_eq)).astype(float),
        ri_c, rd_c, rel_c, ex_c.astype(float), rel_c - rmin, np.log1p(rr),
        np.maximum(0.0, rel_c - 0.052), np.log(cgc), np.full(t_, n_exact), np.full(t_, np.log(n)),
        np.full(t_, n_dzero), s1,
        dcv, dcv / (len(qcv) + 1.0), dcv - dcv[:nref].min(), np.log1p(dcv_rank),
    ]).astype(np.float32)
    return X


def ext_scores(m, name, g, ig, ko_type, ko_flag, year, extras):
    """갈래 2 배들의 1차 점수. 갈래 1 부분을 다시 계산해 _ko_last 의 X·s 와 같은지 확인(다르면 ValueError)."""
    ci, s0, X0 = m._ko_last
    nref = len(ci) if m._ko_nref_last is None else m._ko_nref_last
    nm = unicodedata.normalize("NFC", str(name))
    q = tailnum.query_info(nm)
    cx = np.concatenate([ci.astype(np.int64), extras.astype(np.int64)])
    hp = m.p["hangul"]
    X = base_cols(m.cat, nm, g, ig, float(hp.get("window", 0.10)), cx, nref)
    X = tailnum.patch_dig(X, m.ct, cx, q)
    X = np.hstack([X, m.tables.features(cx, ko_type, ko_flag, year, nref), tailnum.tail_columns(m.ct, cx, q)[:, :4]])
    X = np.hstack([X, CH.channel_features(m.chan, nm, m.chan_enc.take(cx), nref)[:, m.ch_cols]])
    k = len(ci)
    if X.shape != (k + len(extras), X0.shape[1]) or not np.allclose(X[:k], X0, rtol=1e-5, atol=1e-5):
        raise ValueError("br2 feature mismatch")
    for w in ([m.kr2] if m.kr2 is not None else []) + [hp]:
        s = mt.linear_score(w, X)
        if np.allclose(s[:k], s0, rtol=1e-7, atol=1e-6):
            if not np.isfinite(s).all():
                raise ValueError("br2 score")
            return s[k:]
    raise ValueError("br2 weight mismatch")


def features2(m, IX, name, g, ig, p, M, N, win, P, mu, ko_type, ko_flag, year):
    """gate_cd.features 결과에 갈래 2 N 척을 덧붙인 것. 한글 경로가 아니면 None."""
    f = G.features(m, name, g, ig, p, M)
    if f is None or N <= 0:
        return f
    ex, t2, cr2, cc2 = branch2(m, IX, name, g, ig, N, win, P, mu)
    keep = ~np.isin(ex, f["c"])
    r2 = np.flatnonzero(keep)  # 갈래 2 안 원래 순위(시험에서 작은 N 을 앞부분으로 자를 때 씀)
    ex, t2, cr2, cc2 = ex[keep], t2[keep], cr2[keep], cc2[keep]
    if len(ex) == 0:
        return f
    s2 = ext_scores(m, name, g, ig, ko_type, ko_flag, year, ex)
    exm = np.array([any(v is not None and float(v) == float(m.cat.gt[int(c)]) for v in (g, ig)) for c in ex])
    return dict(p=f["p"], c=np.concatenate([f["c"], ex]), s=np.concatenate([f["s"], s2]), t=np.concatenate([f["t"], t2]),
                cr=np.concatenate([f["cr"], cr2]), cc=np.concatenate([f["cc"], cc2]), ex=np.concatenate([f["ex"], exm]),
                n1=len(f["c"]), r2=r2)
