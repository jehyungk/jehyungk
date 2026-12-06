# -*- coding: utf-8 -*-
"""한글 소리 학습(잡음 통로) 추론 모듈 v2 (v3d 후보).  numpy 와 파이썬 표준 라이브러리(re, unicodedata)만 쓴다.
v3c(chan.py) 대비 바뀐 점 (특징 5열의 이름·순서·뜻은 그대로):
  (1) 영어 글자 단위의 앞/뒤 문맥을 늘렸다: 앞 7종(낱말 처음/모음/자음/w/처음 y/sh·ch·zh 또는 x·q·j 뒤/같은 글자 겹침),
      뒤 6종(낱말 끝/모음/자음/h/모음+r+자음·끝/모음+자음+끝 e). 단위 26*7*6 = 1092.
  (2) 이름 맨 앞의 글자 이름 약자(KMTC, ZY, MS, S, St ...)를 '글자 이름 읽기'(에스, 티, 엠 ...)로 읽는 길을 더했다:
      질문 한글 앞부분이 글자 이름 이어붙임과 정확히 같으면 그 부분을 뺀 나머지 이름만 통로로 계산해 보통 길과 합친다.
  (3) 끝의 숫자 낱말(투/쓰리/... , Two/Three/...)은 한글·영어 양쪽에서 점수 계산 전에 뺀다.
"""
import re
import unicodedata

import numpy as np

NEG = -1.0e30
NT = 44
NPC, NNC = 7, 6
NPER = NPC * NNC            # 글자 하나당 문맥 수 42
NU = 26 * NPER              # 1092
PADU = NU
NG = 15
PADG = NG
LMAX = 40

ONS_LABEL = "ㄱㄴㄷㄹㅁㅂㅅㅈㅊㅋㅌㅍㅎ"
VOW_LABEL = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
CODA_LABEL = ["K", "N", "T", "L", "M", "P", "S", "G", "J", "H"]
TOKEN_LABEL = ["O" + c for c in ONS_LABEL] + ["V" + c for c in VOW_LABEL] + ["C" + c for c in CODA_LABEL]
_CHO_TOK = [0, 0, 1, 2, 2, 3, 4, 5, 5, 6, 6, -1, 7, 7, 8, 9, 10, 11, 12]
_JONG_TOK = [-1, 0, 0, 0, 1, 1, 1, 2, 3, 0, 4, 3, 3, 3, 5, 3, 4, 5, 5, 6, 6, 7, 8, 8, 0, 2, 5, 9]

KO_NUMBER_WORDS = {"원", "투", "쓰리", "스리", "포", "파이브", "식스", "세븐", "에이트", "나인", "텐", "일레븐", "트웰브"}
_GLUED = sorted([w for w in KO_NUMBER_WORDS if len(w) >= 2], key=len, reverse=True)
EN_NUMBER_WORDS = {"ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE", "TEN", "ELEVEN", "TWELVE"}


def clean_hangul(text):
    """질문 한글 이름 -> 소리 비교에 쓸 한글 글자만 남긴 문자열(숫자·'제N'·끝 '호'·기호·끝 숫자 낱말 제거)."""
    t = unicodedata.normalize("NFKC", str(text))
    t = re.sub(r"^\s*제\s*\d+", " ", t)
    t = re.sub(r"제?\s*\d+\s*호\s*$", " ", t)
    t = re.sub(r"\d+", " ", t)
    t = "".join(ch for ch in t if "가" <= ch <= "힣" or ch == " ")
    t = t.strip()
    if len(t.replace(" ", "")) >= 3 and t.endswith("호"):
        t = t[:-1]
    toks = t.split()
    if toks:                                           # 끝 숫자 낱말(투, 쓰리 ...)은 숫자 특징이 맡는다
        last = toks[-1]
        if len(toks) >= 2 and last in KO_NUMBER_WORDS:
            t = " ".join(toks[:-1])
        else:
            for w in _GLUED:
                if len(last) >= len(w) + 2 and last.endswith(w):
                    toks[-1] = last[:len(last) - len(w)]
                    t = " ".join(toks)
                    break
    return t


def _tok_list(text):
    out = []
    for ch in text:
        o = ord(ch)
        if 0xAC00 <= o <= 0xD7A3:
            cho, rest = divmod(o - 0xAC00, 588)
            jung, jong = divmod(rest, 28)
            if _CHO_TOK[cho] >= 0:
                out.append(_CHO_TOK[cho])
            out.append(13 + jung)
            if _JONG_TOK[jong] >= 0:
                out.append(34 + _JONG_TOK[jong])
    return out


def hangul_tokens(text):
    return np.array(_tok_list(clean_hangul(text)), dtype=np.int64)


# 영어 알파벳 글자 이름을 한글로 읽는 방법(널리 쓰는 읽기만; 외부 표 없이 손으로 적은 작은 규칙)
LETTER_NAMES = {
    "A": ["에이"], "B": ["비"], "C": ["씨", "시"], "D": ["디"], "E": ["이"], "F": ["에프"], "G": ["지"], "H": ["에이치"],
    "I": ["아이"], "J": ["제이"], "K": ["케이"], "L": ["엘"], "M": ["엠"], "N": ["엔"], "O": ["오"], "P": ["피"], "Q": ["큐"],
    "R": ["알", "아르"], "S": ["에스"], "T": ["티"], "U": ["유"], "V": ["브이", "뷔"], "W": ["더블유", "더블류"], "X": ["엑스"],
    "Y": ["와이"], "Z": ["제트", "지", "제드"],
}
LN_TOK = {}
for _c, _lst in LETTER_NAMES.items():
    _seen = []
    for _s in _lst:
        _t = _tok_list(_s)
        if _t not in _seen:
            _seen.append(_t)
    LN_TOK[_c] = _seen


def prefix_lens(ql, letters):
    """질문 토큰 목록 ql 의 앞부분이 letters(대문자열)의 글자 이름 이어붙임과 같은 길이들."""
    cur = {0}
    for ch in letters:
        nxt = set()
        for k in cur:
            for seq in LN_TOK[ch]:
                if ql[k:k + len(seq)] == seq:
                    nxt.add(k + len(seq))
        cur = nxt
        if not cur:
            return []
    return sorted(cur)


# ---------------------------------------------------------------- 영어 -> 단위
_ROMAN_ALWAYS = {"II", "III", "IV", "VI", "VII", "VIII", "IX", "XI", "XII"}
_ROMAN_TAIL = {"I", "V", "X"}
_V = frozenset("aeiou")


def _is_vowel(ch, k):
    return ch in "aeiou" or (ch == "y" and k > 0)


def _ctx(w, k, ch):
    lw = len(w)
    if k == 0:
        pc = 0
    else:
        p = w[k - 1]
        if p == ch:
            pc = 6
        elif p in _V or (p == "y" and k - 1 > 0):
            pc = 1
        elif p == "w":
            pc = 3
        elif p == "y":
            pc = 4
        elif p in "xqj" or (p == "h" and k >= 2 and w[k - 2] in "scz"):
            pc = 5
        else:
            pc = 2
    if k == lw - 1:
        nc = 0
    else:
        n1 = w[k + 1]
        n1v = n1 in _V or n1 == "y"
        if ch in _V and (not n1v) and k + 2 == lw - 1 and w[k + 2] == "e":
            nc = 5
        elif n1v:
            nc = 1
        elif n1 == "h":
            nc = 3
        elif n1 == "r" and ch in _V and (k + 2 >= lw or w[k + 2] not in _V):
            nc = 4
        else:
            nc = 2
    return pc, nc


def _init_ok(tok, mixed):
    if tok.isupper():
        no_vowel = not any(c in "AEIOU" for c in tok)
        return len(tok) == 1 or (2 <= len(tok) <= 5 and (no_vowel or mixed))
    return 2 <= len(tok) <= 3 and tok[0].isupper() and not any(c in "aeiouAEIOU" for c in tok)   # 'St', 'Ms'


def english_units(name):
    """영어 이름 -> (단위 목록, 자리 목록, 약자 여부, 글자 문자열, 앞쪽 약자 글자(대문자열 또는 ''), 앞쪽 약자를 뺀 이름 문자열)."""
    s = str(name)
    if not s.isascii():  # 속도 개선(v3h): ASCII 글자는 NFKD 정규화로 바뀌지 않고 결합 문자도 없으므로 건너뛰어도 같은 결과다
        s = unicodedata.normalize("NFKD", s)
        s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"\b[Nn][Oo]\.?\s*\d+", " ", s)
    toks = re.findall(r"[A-Za-z]+", s)
    mixed = any(ch.islower() for ch in s) and any(ch.isupper() for ch in s)
    abbr = False
    nt = len(toks)
    lead, lead_open, nlead = "", True, 0
    words = []
    for k, tok in enumerate(toks):
        up = tok.upper()
        if tok.isupper() and (up in _ROMAN_ALWAYS or (up in _ROMAN_TAIL and k == nt - 1 and nt >= 2)):
            continue
        if k == nt - 1 and nt >= 2 and up in EN_NUMBER_WORDS:
            continue
        no_vowel = not any(c in "AEIOU" for c in up)
        if tok.isupper() and (len(tok) == 1 or (2 <= len(tok) <= 5 and (no_vowel or mixed))):
            abbr = True
        if lead_open and len(words) == nlead and _init_ok(tok, mixed):
            lead += up
            nlead += 1
        else:
            lead_open = False
        words.append(tok.lower())
    units, gaps, letters = [], [], []
    for w in words:
        lw = len(w)
        for k, ch in enumerate(w):
            if len(letters) >= LMAX:
                break
            pc, nc = _ctx(w, k, ch)
            units.append((ord(ch) - 97) * NPER + pc * NNC + nc)
            prev_g = 0 if not letters else (1 if _is_vowel(letters[-1][0], letters[-1][1]) else 2)
            next_g = 0 if _is_vowel(ch, k) else 1
            gaps.append((prev_g * 2 + next_g) * 2 + (1 if k == 0 else 0))
            letters.append((ch, k))
    n = len(units)
    tg = 12 if n == 0 else 12 + (1 if _is_vowel(letters[-1][0], letters[-1][1]) else 2)
    gaps.append(tg)
    rest = " ".join(words[nlead:]) if lead else ""
    return units, gaps, abbr, "".join(c for c, _ in letters), lead, rest


class Encoded:
    def __init__(self, U, G, L, abbr, lead=None, rest=None, ridx=None, has_lead=None):
        self.U, self.G, self.L, self.abbr = U, G, L, abbr
        self.has_lead = has_lead    # 불리언 배열: 앞쪽 약자가 있는 행
        self.lead = lead            # 객체 배열: 앞쪽 약자 글자(없으면 '')
        self.rest = rest            # 전체 목록의 Encoded (앞쪽 약자를 뺀 이름; 필요한 행만 나중에 꺼낸다)
        self.ridx = ridx            # 이 객체의 각 행이 rest 의 몇 번째 행인지

    def take(self, idx):
        idx = np.asarray(idx)
        ridx = idx if self.ridx is None else self.ridx[idx]
        return Encoded(self.U[idx], self.G[idx], self.L[idx], self.abbr[idx],
                       None if self.lead is None else self.lead[idx], self.rest, ridx, None if self.has_lead is None else self.has_lead[idx])

    def rest_rows(self, rs):
        ri = rs if self.ridx is None else self.ridx[rs]
        r = self.rest
        return Encoded(r.U[ri], r.G[ri], r.L[ri], r.abbr[ri])


def _encode_plain(units_gaps, lmax=LMAX):
    n = len(units_gaps)
    U = np.full((n, lmax + 1), PADU, dtype=np.int16)
    G = np.full((n, lmax + 1), PADG, dtype=np.int8)
    L = np.zeros(n, dtype=np.int32)
    for r, (units, gaps) in enumerate(units_gaps):
        k = len(units)
        if k:
            U[r, :k] = units
        G[r, :k + 1] = gaps
        L[r] = k
    return U, G, L


def encode_names(names, lmax=LMAX):
    n = len(names)
    main, rest_ug, ab, lead = [], [], np.zeros(n, dtype=bool), np.empty(n, dtype=object)
    for r, nm in enumerate(names):
        units, gaps, a, _, ld, rest = english_units(nm)
        main.append((units, gaps))
        ab[r] = a
        lead[r] = ld
        if ld:
            ru, rg, _, _, _, _ = english_units(rest)
            rest_ug.append((ru, rg))
        else:
            rest_ug.append(([], [12]))
    U, G, L = _encode_plain(main, lmax)
    U2, G2, L2 = _encode_plain(rest_ug, lmax)
    rest_enc = Encoded(U2, G2, L2, np.zeros(n, dtype=bool))
    return Encoded(U, G, L, ab, lead, rest_enc, None, np.array([bool(x) for x in lead], dtype=bool))


class LazyEncoded:
    """encode_names(names) 와 같은 값을 '필요한 행만 그때그때' 만든다(v3h 속도 개선).
    목록 이름 하나의 인코딩은 그 이름 글자만으로 정해지는 순수 함수라서, 어떤 줄이 먼저 오든·몇 줄을 돌리든 같은 행은 항상 같은 값이다.
    take(idx) 가 돌려주는 Encoded 는 encode_names(names).take(idx) 와 배열 하나하나(U, G, L, abbr, lead, has_lead, ridx, rest 의 해당 행)가 같다.
    (줄이 읽는 것은 take 로 꺼낸 행뿐이다. 줄끼리 주고받는 값은 없다.)"""

    def __init__(self, names, lmax=LMAX):
        n = len(names)
        self.names = names
        self.lmax = lmax
        self.n = n
        self.U = np.full((n, lmax + 1), PADU, dtype=np.int16)
        self.G = np.full((n, lmax + 1), PADG, dtype=np.int8)
        self.L = np.zeros(n, dtype=np.int32)
        self.abbr = np.zeros(n, dtype=bool)
        self.lead = np.empty(n, dtype=object)
        self.has_lead = np.zeros(n, dtype=bool)
        # 앞쪽 약자를 뺀 이름의 인코딩(encode_names 에서는 약자가 없는 행도 ([], [12]) 로 채운다 -> 같은 값으로 미리 채워 둔다)
        U2 = np.full((n, lmax + 1), PADU, dtype=np.int16)
        G2 = np.full((n, lmax + 1), PADG, dtype=np.int8)
        G2[:, 0] = 12
        self.rest = Encoded(U2, G2, np.zeros(n, dtype=np.int32), np.zeros(n, dtype=bool))
        self.done = np.zeros(n, dtype=bool)

    def _ensure(self, idx):
        todo = np.unique(idx[~self.done[idx]])
        if len(todo) == 0:
            return
        main, rest_ug, rows = [], [], todo.tolist()
        for r in rows:
            units, gaps, a, _, ld, rest = english_units(self.names[r])
            main.append((units, gaps))
            self.abbr[r] = a
            self.lead[r] = ld
            self.has_lead[r] = bool(ld)
            if ld:
                ru, rg, _, _, _, _ = english_units(rest)
                rest_ug.append((ru, rg))
            else:
                rest_ug.append(([], [12]))
        U, G, L = _encode_plain(main, self.lmax)
        U2, G2, L2 = _encode_plain(rest_ug, self.lmax)
        self.U[todo], self.G[todo], self.L[todo] = U, G, L
        self.rest.U[todo], self.rest.G[todo], self.rest.L[todo] = U2, G2, L2
        self.done[todo] = True

    def take(self, idx):
        idx = np.asarray(idx)
        self._ensure(idx)
        return Encoded(self.U[idx], self.G[idx], self.L[idx], self.abbr[idx], self.lead[idx], self.rest, idx, self.has_lead[idx])


class Chan:
    """LSUB[u, h], LDEL[u], LPI[g], LMV[g], LINS[g, h] 는 v3c 와 같다. LQI/LQN = log q, log(1-q) (앞쪽 약자를 글자 이름으로 읽을 확률)."""

    def __init__(self, LSUB, LDEL, LPI, LMV, LINS, LQI=None, LQN=None):
        self.LSUB = np.asarray(LSUB, dtype=np.float64)
        self.LDEL = np.asarray(LDEL, dtype=np.float64)
        self.LPI = np.asarray(LPI, dtype=np.float64)
        self.LMV = np.asarray(LMV, dtype=np.float64)
        self.LINS = np.asarray(LINS, dtype=np.float64)
        assert self.LSUB.shape == (NU + 1, NT) and self.LDEL.shape == (NU + 1,)
        assert self.LPI.shape == (NG + 1,) and self.LMV.shape == (NG + 1,) and self.LINS.shape == (NG + 1, NT)
        self.LQI = float(np.log(0.8) if LQI is None else LQI)
        self.LQN = float(np.log(0.2) if LQN is None else LQN)
        self.LSUB_T = np.ascontiguousarray(self.LSUB.T)
        self.INSF = np.ascontiguousarray(self.LPI[None, :] + self.LINS.T)

    @classmethod
    def from_json(cls, d):
        return cls(d["LSUB"], d["LDEL"], d["LPI"], d["LMV"], d["LINS"], d["LQI"], d["LQN"])

    def to_json(self, nd=4):
        r = lambda a: np.round(a, nd).tolist()
        return {"LSUB": r(self.LSUB), "LDEL": r(self.LDEL), "LPI": r(self.LPI), "LMV": r(self.LMV), "LINS": r(self.LINS),
                "LQI": round(self.LQI, nd), "LQN": round(self.LQN, nd)}

    def loglik(self, qtok, enc):
        U, G, L = enc.U, enc.G, enc.L
        n = U.shape[0]
        if n == 0:
            return np.zeros(0)
        w = int(L.max()) + 1
        U = U[:, :w].astype(np.int64)
        G = G[:, :w].astype(np.int64)
        LMg = self.LMV[G]
        DELW = LMg + self.LDEL[U]
        S = np.cumsum(DELW, axis=1) - DELW
        A = np.full((n, w), NEG)
        A[:, 0] = 0.0
        lsub = LMg[:, :-1]
        Uh = U[:, :-1]
        for h in qtok:
            A = S + np.logaddexp.accumulate(A - S, axis=1)
            B = A + self.INSF[h][G]
            B[:, 1:] = np.logaddexp(B[:, 1:], A[:, :-1] + lsub + self.LSUB_T[h][Uh])
            A = B
        A = S + np.logaddexp.accumulate(A - S, axis=1)
        ar = np.arange(n)
        return A[ar, L] + self.LMV[G[ar, L]]


MAXQ = 64
NCH = 5
CH_FEATS = ["ch_gap", "ch_gap_n", "ch_rank_log", "ch_gap_abbr", "ch_abbr"]


def channel_ll(chan, qtok, enc):
    """질문 토큰 qtok 에 대한 후보별 로그우도 (앞쪽 약자 '글자 이름 읽기' 길 포함)."""
    ll = chan.loglik(qtok, enc)
    matched = np.zeros(len(ll), dtype=bool)
    if enc.has_lead is not None:
        rows = np.flatnonzero(enc.has_lead)
        if len(rows):
            ql = qtok.tolist()
            extra = np.full(len(ll), -np.inf)
            groups = {}
            for r in rows:
                for k in prefix_lens(ql, enc.lead[r]):
                    groups.setdefault(k, []).append(r)
            for k, rs in groups.items():
                rs = np.asarray(rs)
                sub = enc.rest_rows(rs)
                if len(ql) - k == 0 and int(sub.L.max()) == 0:
                    llr = np.zeros(len(rs))
                else:
                    llr = chan.loglik(qtok[k:], sub)
                extra[rs] = np.logaddexp(extra[rs], chan.LQI + llr)
            m = extra > -np.inf
            if m.any():
                ll[m] = np.logaddexp(ll[m] + chan.LQN, extra[m])
                matched = m
    return ll, matched


def channel_features(chan, name, enc, nref=None):
    """v4a: nref 가 있으면 최댓값·순위를 앞 nref 개(v3j 후보) 기준으로 잰다(v3j 후보의 값은 그대로)."""
    qtok = hangul_tokens(name)[:MAXQ]
    n = enc.U.shape[0]
    if len(qtok) == 0 or n == 0:
        return np.zeros((n, NCH))
    ll, matched = channel_ll(chan, qtok, enc)
    return features_from_ll(ll, len(qtok), enc.abbr & ~matched, nref)   # 글자 이름으로 읽혀 맞은 약자는 '믿을 수 없는 약자' 표시에서 뺀다


def features_from_ll(ll, m, abbr, nref=None):
    ref = ll if nref is None else ll[:nref]
    gap = ll - ref.max()
    rank = np.searchsorted(np.sort(-ref), -ll, side="left").astype(np.float64)   # 나보다 확률이 높은 후보 수(동점은 같은 순위: 후보 순서와 무관)
    ab = abbr.astype(np.float64)
    return np.column_stack([gap, gap / (m + 1.0), np.log1p(rank), gap * ab, ab])
