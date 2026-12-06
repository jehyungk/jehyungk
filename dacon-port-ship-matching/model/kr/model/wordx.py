# -*- coding: utf-8 -*-
"""v4a: 낱말 단위 후보 넣기와 낱말 특징 (numpy 와 파이썬 기본 기능만 쓴다).

약칭·낱말 빠짐·머리글자·순서 바뀜에 강하게 하려고, v3j 의 1차 점수(학습된 선형 점수)는 그대로 두고
  (가) 총톤수 창 안에서 질문의 낱말을 가진 배를 후보에 더하고(영어: 낱말 사전, 한글: 소리 뼈대 낱말을 질문 안에서 찾기)
  (나) 후보마다 낱말 특징(양방향 포함 비율, 드문 낱말 일치, 머리글자 일치, 순서 무시 거리 등)을 문턱 없이 늘 계산해
       v3j 점수와 함께 2차 선형 점수(params.json 의 word_en / word_ko 블록)로 다시 고른다.
쓰는 값: 그 줄의 이름·총톤수, 목록(카탈로그), 모수 숫자뿐. 낱말 표는 목록 이름만으로 정해지는 값이라 줄 순서와 무관하다.
"""
import math
import re
import unicodedata

import numpy as np

# matcher 의 도구를 늦게 받는다(순환 import 방지): bind(matcher_module)
_M = None


def bind(m):
    global _M
    _M = m


_EN_TOK = re.compile(r"[A-Z]+")
_NO_RE = re.compile(r"\b[Nn][Oo]\.?\s*(\d+)")
WLMAX = 12  # 낱말 뼈대 최대 길이


def en_words(name):
    """이름 -> 영어 낱말 목록(대문자, 알파벳만, 'No.' 정리, 악센트 제거)"""
    s = str(name)
    if not s.isascii():
        s = unicodedata.normalize("NFKD", s)
        s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = _NO_RE.sub(r"\1", s).upper()
    return _EN_TOK.findall(s)[:16]


def _dels(w):
    return {w[:i] + w[i + 1:] for i in range(len(w))}


class WordTables:
    """목록 이름의 낱말 표. 영어 표는 처음 영어 줄에서, 한글 표는 처음 한글 줄에서 만든다(목록만의 함수)."""

    def __init__(self, cat):
        self.cat = cat
        self.en_ready = False
        self.ko_ready = False

    # ------------------------------------------------------------ 영어
    def ensure_en(self):
        if self.en_ready:
            return
        cat = self.cat
        n = cat.n
        self.cwords = [tuple(en_words(nm)) for nm in cat.names]
        df = {}
        for ws in self.cwords:
            for w in set(ws):
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log((n + 1.0) / (c + 1.0)) for w, c in df.items()}
        self.idf_unk = math.log(n + 1.0)
        words = sorted(df)
        self.wid = {w: i for i, w in enumerate(words)}
        self.words = words
        own = [[] for _ in words]
        for r, ws in enumerate(self.cwords):
            for w in set(ws):
                own[self.wid[w]].append(r)
        self.wown = [np.array(x, dtype=np.int64) for x in own]
        dk = {}
        for i, w in enumerate(words):
            if len(w) >= 4:
                for k in _dels(w) | {w}:
                    lst = dk.get(k)
                    if lst is None:
                        dk[k] = [i]
                    else:
                        lst.append(i)
        self.dkey = dk
        self.en_ready = True

    def en_match_words(self, q):
        """질문 낱말 q 와 같거나(길이 2 이상) 철자 1개(8글자 이상은 2개) 차이인 목록 낱말 번호들"""
        out = []
        i = self.wid.get(q)
        if i is not None:
            out.append(i)
        if len(q) >= 4:
            seen = set(out)
            lim = 2 if len(q) >= 8 else 1
            for k in _dels(q) | {q}:
                for j in self.dkey.get(k, ()):
                    if j not in seen:
                        seen.add(j)
                        if _M.osa_distance(q, self.words[j]) <= lim:
                            out.append(j)
        return out

    def en_inject(self, qw, vals, window, exclude, M=40):
        """총톤수 창 안에서 질문 낱말을 가진 배(낱말 idf 합 순) 최대 M 개. exclude(이미 후보인 배)는 뺀다."""
        cat = self.cat
        parts, wts = [], []
        for q in set(qw):
            if len(q) < 2:
                continue
            for j in self.en_match_words(q):
                o = self.wown[j]
                if len(o) > 20000:
                    continue
                parts.append(o)
                wts.append(np.full(len(o), self.idf[self.words[j]]))
        if not parts:
            return np.zeros(0, dtype=np.int64)
        idx = np.concatenate(parts)
        wt = np.concatenate(wts)
        if vals:
            lo, hi = min(vals) / (1.0 + window), max(vals) / (1.0 - window)
            g = cat.gt[idx]
            keep = (g >= lo) & (g <= hi)
            idx, wt = idx[keep], wt[keep]
        if len(exclude):
            keep = ~np.isin(idx, exclude)
            idx, wt = idx[keep], wt[keep]
        if len(idx) == 0:
            return np.zeros(0, dtype=np.int64)
        u, inv = np.unique(idx, return_inverse=True)
        sc = np.bincount(inv, weights=wt)
        order = np.lexsort((u, -sc))[:M]
        return u[order]

    def _wsim(self, q, c, cache):
        key = (q, c)
        v = cache.get(key)
        if v is None:
            if q == c:
                v = 1.0
            elif len(q) == 1 or len(c) == 1:
                v = 0.0
            else:
                L = max(len(q), len(c))
                d = _M.osa_distance(q, c)
                v = max(0.0, 1.0 - d / L) if d <= max(1, L // 3) else 0.0
                if v == 0.0 and len(q) >= 3 and c.startswith(q):
                    v = 0.5 * len(q) / len(c)
            cache[key] = v
        return v

    def en_features(self, qname, pool, nref):
        """영어 줄: 후보마다 낱말 특징 (len(pool) x len(EN_WFEATS))"""
        qw = en_words(qname)
        nq = len(qw)
        idf = self.idf
        cap = 9.0
        qidf = [min(idf.get(q, self.idf_unk), cap) for q in qw]
        qcat = "".join(qw)
        qsort = " ".join(sorted(qw))
        peq = _M._peq(qsort) if qsort else None
        cache = {}
        out = np.zeros((len(pool), len(EN_WFEATS)))
        for r, c in enumerate(pool.tolist()):
            cw = self.cwords[c]
            nc = len(cw)
            if nq == 0 or nc == 0:
                out[r, EN_WFEATS.index("nw_diff")] = nc - nq
                continue
            sim = np.array([[self._wsim(q, w, cache) for w in cw] for q in qw])
            bq = sim.max(axis=1)
            bc = sim.max(axis=0)
            cidf = np.array([min(idf.get(w, self.idf_unk), cap) for w in cw])
            qwt = np.array([cidf[int(np.argmax(sim[k]))] if bq[k] >= 0.5 else (1.0 if len(qw[k]) == 1 else qidf[k]) for k in range(nq)])
            # 머리글자: 한 글자 질문 낱말이 아직 안 맞은 후보 낱말의 첫 글자와 같으면
            init = 0.0
            used = bc >= 0.5
            for k in range(nq):
                if len(qw[k]) == 1:
                    for j in range(nc):
                        if not used[j] and cw[j][0] == qw[k]:
                            init += 1.0
                            used[j] = True
                            bq[k] = max(bq[k], 0.7)
                            break
            # 순서: 맞은 짝의 위치가 뒤집힌 횟수
            pos = [int(np.argmax(sim[k])) for k in range(nq) if sim[k].max() >= 0.5]
            inv = sum(1 for a in range(len(pos)) for b in range(a + 1, len(pos)) if pos[a] > pos[b])
            ccat = "".join(cw)
            csort = " ".join(sorted(cw))
            ts = _M.osa_bits(peq, len(qsort), csort) / max(len(qsort), len(csort), 1)
            missc = bc < 0.5
            hit = bc >= 0.75
            out[r] = (
                float((qwt * bq).sum() / qwt.sum()),
                float((cidf * bc).sum() / cidf.sum()),
                float(bq.mean()),
                float(bc.mean()),
                float((bq < 0.5).sum()),
                float(missc.sum()),
                float((cidf * missc).sum()),
                init,
                float(inv),
                ts,
                float(len(qcat) >= 3 and qcat in ccat),
                float(len(ccat) >= 3 and ccat in qcat),
                float(cidf[hit].max()) if hit.any() else 0.0,
                float(nc - nq),
            )
        return out

    # ------------------------------------------------------------ 한글
    def ensure_ko(self):
        if self.ko_ready:
            return
        cat = self.cat
        self.ensure_en()
        own, slot, keys, sidf, letters = [], [], [], [], []
        ptr = np.zeros(cat.n + 1, dtype=np.int64)
        nslot = np.zeros(cat.n, dtype=np.int64)
        idf = self.idf
        for r, nm in enumerate(cat.names):
            s = _M._prep_text(nm)
            k = 0
            for tok in _M._TOK_RE.findall(s)[:16]:
                e = _M._TOK_CACHE.get(tok, False)
                if e is False:
                    e = _M._tok_entry(tok)
                if e is None:
                    continue
                abbr, no_vowel, kc, cv, sc, sv, _, _ = e
                reads = [kc]
                if abbr and sc and sc != kc:
                    reads.append(sc)
                reads = [x[:WLMAX] for x in reads if x]
                if not reads:
                    continue
                for x in reads:
                    own.append(r)
                    slot.append(k)
                    keys.append(x)
                    sidf.append(idf.get(tok.upper(), self.idf_unk))
                    letters.append(ord(tok[0].upper()))
                k += 1
            nslot[r] = k
            ptr[r + 1] = len(own)
        self.k_own = np.array(own, dtype=np.int64)
        self.k_slot = np.array(slot, dtype=np.int64)
        self.k_idf = np.array(sidf, dtype=np.float64)
        self.k_mat, self.k_len = _M.encode(keys, WLMAX)
        self.k_ptr = ptr
        self.k_nslot = nslot
        self.k_letter = np.array(letters, dtype=np.int64)
        self.ko_ready = True

    def rows_of(self, cands):
        """후보 번호 배열 -> (낱말 행 번호 배열, 각 행의 후보 위치)"""
        st = self.k_ptr[cands]
        cnt = self.k_ptr[cands + 1] - st
        tot = int(cnt.sum())
        if tot == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        posn = np.repeat(np.arange(len(cands)), cnt)
        off = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        return np.repeat(st, cnt) + off, posn


def dp_semi(qi, cmT, lens, costs, free_q, free_c):
    """질문 뼈대 글자들 qi(바깥 반복)와 후보 뼈대 묶음 cmT (Lg x ng) 사이의 가중 편집 거리.
    free_q=True: 질문의 앞·뒤를 공짜로 건너뜀(후보가 질문 안의 어딘가에 들어 있는 정도).
    free_c=True: 후보의 앞·뒤를 공짜로 건너뜀(질문이 후보 안의 어딘가에 들어 있는 정도)."""
    sub, dele, ins = costs
    Lg, ng = cmT.shape
    ar = np.arange(ng)
    ins_c = ins[cmT]
    prev = np.zeros((Lg + 1, ng))
    if Lg and not free_c:
        np.cumsum(ins_c, axis=0, out=prev[1:])
    best = prev[lens, ar].copy() if free_q else None
    tmp = np.empty(ng)
    for a in qi:
        sc = sub[a][cmT]
        X = prev + dele[a]
        cur = np.empty_like(prev)
        cur[0] = 0.0 if free_q else X[0]
        if Lg:
            Mm = np.minimum(X[1:], prev[:-1] + sc)
            for j in range(1, Lg + 1):
                np.add(cur[j - 1], ins_c[j - 1], out=tmp)
                np.minimum(Mm[j - 1], tmp, out=cur[j])
        prev = cur
        if free_q:
            np.minimum(best, prev[lens, ar], out=best)
    if free_q:
        return best
    if free_c:
        jj = np.arange(Lg + 1)[:, None]
        return np.where(jj <= lens[None, :], prev, np.inf).min(axis=0)
    return prev[lens, ar]


# ---------------------------------------------------------------- 한글 질문 낱말
_KO_NUM = {"원", "투", "쓰리", "스리", "포", "파이브", "식스", "세븐", "에이트", "나인", "텐"}


def ko_query_words(name, letter_names):
    """한글 이름 -> [(종류, 뼈대, 글자들)]. 종류: 'w'(낱말), 'i'(머리글자 후보: 영어 한 글자 또는 한글 글자 이름)."""
    t = unicodedata.normalize("NFKC", str(name))
    t = re.sub(r"^\s*제\s*\d+", " ", t)
    t = re.sub(r"제?\s*\d+\s*호\s*$", " ", t)
    t = re.sub(r"\d+", " ", t)
    t = re.sub(r"([가-힣])([A-Za-z])", r"\1 \2", t)
    t = re.sub(r"([A-Za-z])([가-힣])", r"\1 \2", t)
    t = "".join(ch if ("가" <= ch <= "힣" or ch.isascii() and ch.isalpha()) else " " for ch in t)
    toks = t.split()
    if toks:
        last = toks[-1]
        if len(toks) >= 2 and last in _KO_NUM:
            toks = toks[:-1]
        elif len(last) >= 3 and last.endswith("호") and len("".join(toks)) >= 3:
            toks[-1] = last[:-1]
    out = []
    for w in toks[:12]:
        if "가" <= w[0] <= "힣":
            if w in letter_names:
                out.append(("i", _M._hangul_syllables_key(w), letter_names[w]))
            else:
                k = _M._hangul_syllables_key(w)
                if k:
                    out.append(("w", k[:WLMAX * 2], ""))
        else:
            if len(w) == 1:
                out.append(("i", _M._spell_word(w.upper()), w.upper()))
            else:
                info = _M.english_info(w)
                k = info["keys"][-1]
                if k:
                    out.append(("w", k[:WLMAX * 2], ""))
    return out


EN_WFEATS = ["cov_q_w", "cov_c_w", "cov_q", "cov_c", "miss_q", "miss_c", "miss_c_idf", "init_hit", "order_inv", "tsort",
             "sub_qc", "sub_cq", "rare_hit", "nw_diff"]
KO_WFEATS = ["kc_cov_w", "kc_cov", "kc_miss", "kc_miss_idf", "kq_cov", "kq_miss", "k_init", "k_nw_diff", "k_rare",
             "k_sg_full", "k_sg_rev"]


def ko_features(T, cat, qwords, pool):
    """한글 줄: 후보마다 낱말 특징 (len(pool) x len(KO_WFEATS)). qwords = ko_query_words(...)"""
    n = len(pool)
    out = np.zeros((n, len(KO_WFEATS)))
    rows, posn = T.rows_of(pool)
    words = [w for w in qwords if w[0] == "w"]
    inits = [w for w in qwords if w[0] == "i"]
    full = "".join(w[1] for w in qwords if w[1])[:40]
    nslot = T.k_nslot[pool].astype(np.float64)
    out[:, KO_WFEATS.index("k_nw_diff")] = nslot - len(qwords)
    if len(rows) == 0 or not full:
        return out
    costs = cat.costs
    sub, dele, ins = costs
    lens = T.k_len[rows].astype(np.int64)
    Lg = int(lens.max())
    cmT = np.ascontiguousarray(T.k_mat[rows, :max(Lg, 1)].T, dtype=np.intp)
    qi = [_M.CIDX[ch] for ch in full]
    # (a) 후보 낱말이 질문 안에 들어 있는 정도
    d = dp_semi(qi, cmT, lens, costs, True, False)
    inscost = ins[cmT].sum(axis=0)
    cov = np.clip(1.0 - d / np.maximum(inscost, 1e-9), 0.0, 1.0)
    # 같은 낱말 칸(읽기 2가지)은 큰 쪽
    key = posn * 64 + T.k_slot[rows]
    uk, inv = np.unique(key, return_inverse=True)
    scov = np.full(len(uk), -1.0)
    np.maximum.at(scov, inv, cov)
    sidf = np.zeros(len(uk))
    np.maximum.at(sidf, inv, np.minimum(T.k_idf[rows], 9.0))
    slen = np.zeros(len(uk))
    np.maximum.at(slen, inv, lens.astype(np.float64))
    sp = uk // 64
    # 짧은 뼈대(1글자)는 어디에나 들어 있어 믿기 어렵다 -> 덮음 값을 줄인다
    scov_eff = scov * np.minimum(1.0, slen / 2.0)
    wsum = np.bincount(sp, weights=sidf, minlength=n)
    out[:, 0] = np.bincount(sp, weights=sidf * scov_eff, minlength=n) / np.maximum(wsum, 1e-9)
    cnt = np.bincount(sp, minlength=n).astype(np.float64)
    out[:, 1] = np.bincount(sp, weights=scov_eff, minlength=n) / np.maximum(cnt, 1.0)
    miss = scov_eff < 0.5
    out[:, 2] = np.bincount(sp, weights=miss.astype(np.float64), minlength=n)
    out[:, 3] = np.bincount(sp, weights=sidf * miss, minlength=n)
    hit = scov_eff >= 0.75
    rare = np.zeros(n)
    np.maximum.at(rare, sp[hit], sidf[hit])
    out[:, 8] = rare
    # (b) 질문 낱말이 후보 이름 전체 안에 들어 있는 정도 (후보 이름 전체 뼈대 = cat.mat1)
    cat.ensure_keys(pool)
    cl = cat.len1[pool].astype(np.int64)
    Lc = int(cl.max()) if n else 0
    cfT = np.ascontiguousarray(cat.mat1[pool, :max(Lc, 1)].T, dtype=np.intp)
    if words:
        acc = np.zeros(n)
        nmiss = np.zeros(n)
        for _, k, _ in words:
            qk = [_M.CIDX[ch] for ch in k]
            dq = dp_semi(qk, cfT, cl, costs, False, True)
            dc = float(sum(dele[a] for a in qk))
            cq = np.clip(1.0 - dq / max(dc, 1e-9), 0.0, 1.0)
            if len(k) <= 1:
                cq = cq * 0.5
            acc += cq
            nmiss += cq < 0.5
        out[:, 4] = acc / len(words)
        out[:, 5] = nmiss
    # 머리글자: 질문의 머리글자 후보 글자가 '덮이지 않은' 후보 낱말의 첫 글자와 같으면
    if inits:
        letters = T.k_letter[rows]
        hit_i = np.zeros(n)
        for _, _, chars in inits:
            m = np.zeros(len(rows), dtype=bool)
            for ch in chars:
                m |= letters == ord(ch)
            m &= cov < 0.5
            h = np.zeros(n)
            np.maximum.at(h, posn[m], 1.0)
            hit_i += h
        out[:, 6] = hit_i
    # 질문 전체가 후보 안에 / 후보 전체가 질문 안에
    dq = dp_semi(qi, cfT, cl, costs, False, True)
    dc = float(sum(dele[a] for a in qi))
    out[:, 9] = np.clip(dq / max(dc, 1e-9), 0.0, 2.0)
    dr = dp_semi(qi, cfT, cl, costs, True, False)
    ic = ins[cfT].sum(axis=0)
    out[:, 10] = np.clip(dr / np.maximum(ic, 1e-9), 0.0, 2.0)
    return out


def ko_inject(T, cat, qwords, cands, exclude_mask, M=30):
    """총톤수 창 안의 후보 cands 중, 질문 안에 낱말(뼈대 2글자 이상)이 들어 있는 배를 idf 합 순으로 최대 M 개(cands 안의 위치)."""
    words = [w for w in qwords if w[1]]
    full = "".join(w[1] for w in words)[:40]
    if len(full) < 2 or len(cands) == 0:
        return np.zeros(0, dtype=np.int64)
    sel = np.flatnonzero(~exclude_mask)
    if len(sel) == 0:
        return np.zeros(0, dtype=np.int64)
    rows, posn = T.rows_of(cands[sel])
    if len(rows) == 0:
        return np.zeros(0, dtype=np.int64)
    lens = T.k_len[rows].astype(np.int64)
    ok = lens >= 2
    rows, posn, lens = rows[ok], posn[ok], lens[ok]
    if len(rows) == 0:
        return np.zeros(0, dtype=np.int64)
    sub, dele, ins = cat.costs
    out = np.empty(len(rows))
    # 길이별로 묶어 계산(긴 낱말이 짧은 낱말 계산을 늘리지 않게)
    qi = [_M.CIDX[ch] for ch in full]
    for lo, hi in ((1, 3), (3, 5), (5, 8), (8, 99)):
        m = (lens > lo) & (lens <= hi) if lo > 1 else (lens <= hi)
        if not m.any():
            continue
        rr = rows[m]
        ln = lens[m]
        cmT = np.ascontiguousarray(T.k_mat[rr, :int(ln.max())].T, dtype=np.intp)
        d = dp_semi(qi, cmT, ln, cat.costs, True, False)
        out[m] = 1.0 - d / np.maximum(ins[cmT].sum(axis=0), 1e-9)
    good = out >= 0.6
    if not good.any():
        return np.zeros(0, dtype=np.int64)
    w = np.minimum(T.k_idf[rows], 9.0) * np.minimum(1.0, (lens - 1) / 2.0) * good
    # 같은 칸 두 읽기 -> 큰 쪽
    key = posn * 64 + T.k_slot[rows]
    uk, inv = np.unique(key, return_inverse=True)
    sw = np.zeros(len(uk))
    np.maximum.at(sw, inv, w)
    sc = np.bincount(uk // 64, weights=sw, minlength=len(sel))
    pos_ = np.flatnonzero(sc > 0)
    if len(pos_) == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.lexsort((pos_, -sc[pos_]))[:M]
    return sel[pos_[order]]
