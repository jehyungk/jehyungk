# -*- coding: utf-8 -*-
"""제출33(영어 고르기 v6 재구성): 영어 줄 후보를 넓히고, 개명 구제 답을 '최종 답'이 아니라 '후보 + 특징 2개'로 넣어
LightGBM(lambdarank, 텍스트 모델 여러 개 평균)이 고르게 한다. numpy 와 파이썬 기본 기능, lightgbm 만 쓴다.
후보 = v4c 선형 점수 상위 30척 + 질문 낱말을 가진 배 40척 + 약칭 짝 20척 + 글자 구성이 가까운 배 25척 + 개명 구제가 고른 배.
쓰는 값: 그 줄 자신의 이름·총톤수·선종·국적·입항 연도, 공식 목록, 모수 파일의 숫자뿐(줄 순서와 무관).
"""
import math

import numpy as np

_M = None  # matcher 모듈(순환 import 방지: bind 로 받는다)
_W = None  # wordx 모듈


def bind(m, w):
    global _M, _W
    _M, _W = m, w


VERSION = 1
TOPM = 30        # v4c 선형 점수 상위 몇 척
M_WORD = 40      # 질문 낱말 후보(총톤수 ±WINDOW 창 안)
M_ABBR = 20      # 약칭 짝 후보(총톤수 ±WINDOW 창 안)
M_WORD_WIDE = 30  # (판3) 질문 낱말 후보(창 없이, 총톤수 차이는 벌점으로)
M_ABBR_WIDE = 15  # (판3) 약칭 짝 후보(창 없이)
M_CHAR = 25      # 글자 구성 후보(목록 전체, 총톤수 무시)
WINDOW = 0.10    # 창 안 낱말·약칭 후보의 총톤수 창(v4c 영어 창과 같음). 총톤수가 없으면 창 없음
PEN_TON = 3.0    # 낱말·약칭 후보 순위: 점수 = 맞은 낱말 idf 합 - PEN_TON*min(총톤수 상대 차이, 1) - PEN_CHAR*글자 구성 거리
PEN_CHAR = 0.05
KEY_CAP = 400    # 약칭 열쇠 하나에 걸린 목록 낱말이 이보다 많으면 그 열쇠는 쓰지 않는다(너무 흔함)
OWN_CAP = 20000  # 낱말 하나를 가진 배가 이보다 많으면 쓰지 않는다(wordx.en_inject 와 같음)
_VOW = set("AEIOU")

ADD_FEATS = ["s", "s_gap", "s_rank_log", "in_base", "in_top", "from_word", "from_abbr", "from_char", "from_wide",
             "abbr_hit", "abbr_idf", "char_rank_log", "is_rescue", "rescue_fired", "gt_blank", "flag_blank", "type_blank"]


def feat_names():
    return list(_M.E_FEATS + _M.EXTRA_FEATS) + ADD_FEATS + list(_W.EN_WFEATS)


# 고른 뒤 규칙 2개(5겹 겹 밖 점수로 정함, 분석\에이전트작업\제출33\diag_rule2.py·diag_guard2.py)
# R1 개명 구제(좁게): 구제가 작동했고, 구제 답 총톤수가 질문과 거의 같고(0.15% 안), 모델 답은 총톤수가 1% 이상 다르고 이름도 많이 다르며
#    (철자거리 4 이상·질문 덮음 0.5 이하·약칭/머리글자 일치 없음) 같은 희귀 낱말·삼글자 겹침으로만 끌려온 자매선 모양이고,
#    구제 답의 국적·선종이 모델 답보다 나쁘지 않으면 -> 구제 답.
# R2 톤수 빈칸 지킴: 질문 총톤수가 비었고, v1 판 답(상위 30 중 en_rank 1등)의 철자거리가 1 이하이고, 모델 점수 차(모델 답 - v1 답)가 1.0 미만 -> v1 답.
#    (10-30 문턱 0.5 -> 1.0: 씨앗 3개 5겹(m2s3)에서 0.5 면 원본 줄 1줄을 v1 판보다 잃어서. 0.7 이상이면 잃음 0, 여유를 두어 1.0)
RULES = dict(r1_resc_rel=0.0015, r1_new_rel=0.01, r1_new_osa=4, r1_new_cov=0.5, r1_rare=6.0, r1_tri=0.25, r1_resc_flag=-1.0,
             r2_osa=1, r2_margin=1.0)


def consts():
    return dict(version=VERSION, topm=TOPM, m_word=M_WORD, m_abbr=M_ABBR, m_char=M_CHAR, window=WINDOW, key_cap=KEY_CAP,
                pen_ton=PEN_TON, pen_char=PEN_CHAR, m_word_wide=M_WORD_WIDE, m_abbr_wide=M_ABBR_WIDE, variant=3, rules=dict(RULES))


def final_pick(Z, p, v1_scores):
    """모델 점수 p(후보마다)로 1등을 고른 뒤 R1·R2 를 적용한 후보 위치(0부터).
    v1_scores(Z34) -> v1 판 en_rank 점수 배열; 톤수 빈칸 줄에서만 부른다. 학습 시험(report)과 패키지가 같이 쓴다."""
    fn = feat_names()
    c = {n: i for i, n in enumerate(fn)}
    R = RULES
    jn = int(np.flatnonzero(p >= p.max() - 1e-12)[0])
    if Z[0, c["rescue_fired"]] > 0.5:
        jr = int(np.flatnonzero(Z[:, c["is_rescue"]] > 0.5)[0])
        n, r = Z[jn], Z[jr]
        if (jn != jr and r[c["rel"]] <= R["r1_resc_rel"] + 1e-12 and n[c["rel"]] >= R["r1_new_rel"] and n[c["osa"]] >= R["r1_new_osa"]
                and n[c["cov_q"]] <= R["r1_new_cov"] and n[c["abbr_hit"]] == 0 and n[c["init_hit"]] == 0
                and n[c["rare_hit"]] >= R["r1_rare"] and n[c["tri_jacc"]] >= R["r1_tri"]
                and r[c["flag_lp"]] >= R["r1_resc_flag"] and r[c["type_lp"]] >= n[c["type_lp"]] - 1e-9):
            jn = jr
        return jn  # 구제가 작동한 줄은 총톤수가 있는 줄뿐이라 R2 대상이 아님
    if Z[0, c["gt_blank"]] > 0.5:
        it = Z[:, c["in_top"]] > 0.5
        pv = np.asarray(v1_scores(np.ascontiguousarray(Z[it][:, :34])), dtype=float)
        j1 = int(np.flatnonzero(it)[int(np.argmax(pv))])
        if Z[j1, c["osa"]] <= R["r2_osa"] and (p[jn] - p[j1]) < R["r2_margin"]:
            return j1
    return jn


def devowel(w):
    """첫 글자 + 나머지 자음(모음 빼고, 같은 글자 연속은 하나로)"""
    if not w:
        return w
    out = [w[0]]
    for ch in w[1:]:
        if ch in _VOW:
            continue
        if ch != out[-1]:
            out.append(ch)
    return "".join(out)


class AbbrIndex:
    """목록 이름 낱말의 약칭 열쇠 표(목록만의 함수, 처음 영어 줄에서 한 번 만든다).
    P:<앞 2~6글자> -> 낱말들, K:<자음 뼈대> -> 낱말들, 머리글자 2~4개 -> 배들"""

    def __init__(self, T, cat):
        T.ensure_en()
        keys = {}
        for i, w in enumerate(T.words):
            if len(w) < 4:
                continue
            for L in range(2, min(len(w) - 1, 6) + 1):
                keys.setdefault("P:" + w[:L], []).append(i)
            sk = devowel(w)
            if sk != w and len(sk) >= 2:
                keys.setdefault("K:" + sk, []).append(i)
        self.wkeys = {k: np.array(v, dtype=np.int64) for k, v in keys.items() if len(v) <= KEY_CAP}
        ini = {}
        for r, ws in enumerate(T.cwords):
            if 2 <= len(ws) <= 6:
                s = "".join(x[0] for x in ws)
                for a in range(len(s)):
                    for b in range(a + 2, min(len(s), a + 4) + 1):
                        ini.setdefault(s[a:b], []).append(r)
        n = cat.n
        self.ini = {k: np.array(sorted(set(v)), dtype=np.int64) for k, v in ini.items() if len(v) <= OWN_CAP}
        self.ini_idf = {k: math.log((n + 1.0) / (len(v) + 1.0)) for k, v in self.ini.items()}
        self._wm = {}

    def word_matches(self, q, T):
        """질문 낱말 q 의 약칭 짝이 되는 목록 낱말 번호들(q 자신과 같은 낱말은 뺌). 목록만의 함수라 기억해 둔다."""
        r = self._wm.get(q)
        if r is not None:
            return r
        r = np.zeros(0, dtype=np.int64)
        if len(q) >= 2:
            parts = []
            a = self.wkeys.get("P:" + q)
            if a is not None:
                parts.append(a)
            if len(q) >= 3:
                b = self.wkeys.get("K:" + devowel(q))
                if b is not None:
                    parts.append(b)
            if parts:
                r = np.unique(np.concatenate(parts))
                j = T.wid.get(q)
                if j is not None:
                    r = r[r != j]
        if len(self._wm) < 200000:
            self._wm[q] = r
        return r


def _rank_pick(cat, idx, wt, vals, sc_all, exclude, M, window):
    """(배 번호, 무게) 모음 -> 배마다 무게 합 - 총톤수 차이 벌점 - 글자 구성 벌점 순 상위 M (exclude 는 뺌).
    window > 0 이고 총톤수가 있으면 그 창 안의 배만."""
    if not len(idx):
        return np.zeros(0, dtype=np.int64)
    u, inv = np.unique(idx, return_inverse=True)
    sc = np.bincount(inv, weights=wt)
    if window > 0 and vals:
        lo, hi = min(vals) / (1.0 + window), max(vals) / (1.0 - window)
        g = cat.gt[u]
        keep = (g >= lo) & (g <= hi)
        u, sc = u[keep], sc[keep]
    if len(exclude) and len(u):
        keep = ~np.isin(u, exclude)
        u, sc = u[keep], sc[keep]
    if len(u) == 0:
        return np.zeros(0, dtype=np.int64)
    pen = PEN_CHAR * sc_all[u]
    if vals:
        cg = cat.gt[u]
        rel = np.min([np.abs(v - cg) / np.maximum(cg, 1.0) for v in vals], axis=0)
        rel = np.where(cg > 0, rel, 1.0)
        pen = pen + PEN_TON * np.minimum(rel, 1.0)
    order = np.lexsort((u, -(sc - pen)))[:M]
    return u[order].astype(np.int64)


def word_inject(T, cat, qw, vals, sc_all, exclude, M, window):
    """질문 낱말 후보: 질문 낱말과 같거나 철자 1개(8글자 이상 2개) 차이인 낱말을 가진 배(wordx 의 낱말 찾기 그대로)."""
    parts, wts = [], []
    for q in sorted(set(qw)):
        if len(q) < 2:
            continue
        for j in T.en_match_words(q):
            o = T.wown[j]
            if len(o) > OWN_CAP:
                continue
            parts.append(o)
            wts.append(np.full(len(o), T.idf[T.words[j]]))
    if not parts:
        return np.zeros(0, dtype=np.int64)
    return _rank_pick(cat, np.concatenate(parts), np.concatenate(wts), vals, sc_all, exclude, M, window)


def abbr_inject(A, T, cat, qw, vals, sc_all, exclude, M, window):
    """약칭 짝 후보: 질문 낱말이 목록 낱말의 앞부분·자음 뼈대이거나, 목록 이름 머리글자와 같은 배."""
    parts, wts = [], []
    for q in sorted(set(qw)):
        for j in A.word_matches(q, T).tolist():
            o = T.wown[j]
            if len(o) > OWN_CAP:
                continue
            parts.append(o)
            wts.append(np.full(len(o), T.idf[T.words[j]]))
        if 2 <= len(q) <= 4:
            o = A.ini.get(q)
            if o is not None:
                parts.append(o)
                wts.append(np.full(len(o), A.ini_idf[q]))
    if not parts:
        return np.zeros(0, dtype=np.int64)
    return _rank_pick(cat, np.concatenate(parts), np.concatenate(wts), vals, sc_all, exclude, M, window)


def char_all(cat, name):
    """목록 전체의 글자 구성 거리(L1 + 0.5*길이 차이). 총톤수 무시."""
    qn = _M.norm_en(name)[:64]
    qlen = len(qn)
    qc = {}
    for ch in qn:
        qc[ch] = qc.get(ch, 0) + 1
    qpairs = [(_M.LIDX[ch], c) for ch, c in qc.items()]
    L1 = _M._l1_from_counts(cat.cntT, slice(None), cat.nlen, qlen, qpairs)
    return L1 + 0.5 * np.abs(cat.nlen.astype(np.float64) - qlen)


def char_inject(sc_all, exclude, M=M_CHAR):
    k = min(len(sc_all), M + len(exclude) + 1)
    top = np.argpartition(sc_all, k - 1)[:k]
    top = top[np.lexsort((top, sc_all[top]))]
    if len(exclude):
        top = top[~np.isin(top, exclude)]
    return top[:M].astype(np.int64)


def abbr_cols(A, T, qw, ci):
    """후보마다: 약칭(앞부분·자음 뼈대·머리글자)으로만 맞는 질문 낱말 수, 그 idf 합"""
    hit = np.zeros(len(ci))
    idf = np.zeros(len(ci))
    if not qw:
        return hit, idf
    sets = []
    for q in sorted(set(qw)):
        ws = set(T.words[j] for j in A.word_matches(q, T).tolist())
        sets.append((q, ws))
    for r, c in enumerate(ci.tolist()):
        cw = T.cwords[c]
        cws = set(cw)
        ini = "".join(x[0] for x in cw)
        for q, ws in sets:
            if q in cws:
                continue
            mm = [w for w in cws if w in ws]
            if mm:
                hit[r] += 1.0
                idf[r] += max(T.idf.get(w, T.idf_unk) for w in mm)
            elif 2 <= len(q) <= 4 and len(cw) >= 2 and q in ini:
                hit[r] += 1.0
                idf[r] += 1.0
    return hit, idf


def build_row(mt, name, g, ig, ko_type, ko_flag, year, want_v1=False):
    """영어 줄 하나 -> dict(ci=후보 목록 번호 배열, Z=특징 행렬, rescue=구제 답 또는 None, base=v4c 선형 1등)
    want_v1=True 면 v4c 답(구제 우선)·v1 답(LightGBM 상위 30 + 구제 우선)·v1 구제 끔 답도 함께 (시험용).
    mt = matcher.Matcher."""
    cat = mt.cat
    T = mt.wt
    T.ensure_en()
    A = mt.en6_abbr()
    ep = mt.p["english"]
    qw = _W.en_words(name)
    vals = [v for v in (g, ig) if v is not None]
    sc_all = char_all(cat, name)
    holder = {}

    def run(more=()):
        def fn(pool, vals_):
            holder["nref"] = len(pool)
            ex_w = word_inject(T, cat, qw, vals_, sc_all, pool, M_WORD, WINDOW)
            ex1 = np.concatenate([pool, ex_w])
            ex_ww = word_inject(T, cat, qw, vals_, sc_all, ex1, M_WORD_WIDE, 0.0)
            ex1 = np.concatenate([ex1, ex_ww])
            ex_a = abbr_inject(A, T, cat, qw, vals_, sc_all, ex1, M_ABBR, WINDOW)
            ex2 = np.concatenate([ex1, ex_a])
            ex_aw = abbr_inject(A, T, cat, qw, vals_, sc_all, ex2, M_ABBR_WIDE, 0.0)
            ex2 = np.concatenate([ex2, ex_aw])
            ex_c = char_inject(sc_all, ex2, M=M_CHAR)
            ex3 = np.concatenate([ex2, ex_c])
            mo = np.array([x for x in more if not np.isin(x, ex3)], dtype=np.int64)
            holder["n"] = (len(ex_w), len(ex_ww), len(ex_a), len(ex_aw), len(ex_c))
            return np.concatenate([ex_w, ex_ww, ex_a, ex_aw, ex_c, mo]).astype(np.int64)
        ci, X = _M.english_features(cat, name, g, ig, K=int(ep.get("K", 60)), window=float(ep.get("window", 0.10)), extra_fn=fn)
        nref = holder["nref"]
        X = np.hstack([X, mt.tables.features(ci, ko_type, ko_flag, year, nref)])
        return ci, X, nref

    ci, X, nref = run()
    s = _M.linear_score(ep, X)
    base = int(ci[int(np.argmax(s[:nref]))])
    rj = None
    if mt.rescue is not None:
        rj = mt._rescue_pick(name, g, ig, ci[:nref], X[:nref, mt._osa_col], s[:nref], ko_type, ko_flag, year)
    out = {}
    if want_v1:
        v1 = base
        if mt.en_rank is not None:
            v1 = mt._en_rank_pick(ci, X, s, nref, base)
        out["v4c"] = rj if rj is not None else base
        out["v1"] = rj if rj is not None else v1
        out["v1_norescue"] = v1
    if rj is not None and not np.isin(rj, ci):
        ci, X, nref2 = run(more=(rj,))
        s = _M.linear_score(ep, X)
    nw, nww, na, naw, nc = holder["n"]
    m = len(ci)
    order = np.argsort(-s[:nref], kind="stable")
    top = order[:TOPM]
    sel = np.concatenate([top, np.arange(nref, m)]).astype(np.int64)
    if rj is not None:
        pr = np.flatnonzero(ci == rj)
        if len(pr) and not np.isin(pr[0], sel):
            sel = np.concatenate([sel, pr[:1]])
    cs = ci[sel]
    smax = float(s[:nref].max())
    rank_all = np.empty(m)
    rank_all[np.argsort(-s, kind="stable")] = np.arange(m)
    srt = np.sort(sc_all)
    char_rank = np.searchsorted(srt, sc_all[cs], "left")
    ah, ai = abbr_cols(A, T, qw, cs)
    k = len(sel)
    b1 = nref + nw
    b2 = b1 + nww
    b3 = b2 + na
    b4 = b3 + naw
    b5 = b4 + nc
    fw = ((sel >= nref) & (sel < b2)).astype(float)
    fa = ((sel >= b2) & (sel < b4)).astype(float)
    fc = ((sel >= b4) & (sel < b5)).astype(float)
    fwide = (((sel >= b1) & (sel < b2)) | ((sel >= b3) & (sel < b4))).astype(float)
    in_top = np.isin(sel, top).astype(float)
    isr = (cs == rj).astype(float) if rj is not None else np.zeros(k)
    Wf = T.en_features(name, cs, k)
    add = np.column_stack([
        s[sel], s[sel] - smax, np.log1p(rank_all[sel]), (sel < nref).astype(float), in_top, fw, fa, fc, fwide,
        ah, ai, np.log1p(char_rank.astype(float)), isr, np.full(k, 1.0 if rj is not None else 0.0),
        np.full(k, 0.0 if vals else 1.0), np.full(k, 0.0 if ko_flag else 1.0), np.full(k, 0.0 if ko_type else 1.0),
    ])
    Z = np.hstack([X[sel].astype(np.float64), add, Wf]).astype(np.float32)
    out.update(ci=cs, Z=Z, rescue=rj, base=base)
    return out
