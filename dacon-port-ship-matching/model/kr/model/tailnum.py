# -*- coding: utf-8 -*-
"""끝 숫자(trailing number) 특징 모듈.  numpy 와 파이썬 표준 기능만 쓴다(추론에 넣어도 되는 모양).

한글 이름이 숫자로 끝나거나(아라비아 숫자, '3호', '제2호'), 숫자 낱말('투','쓰리',...)로 끝나면 그 값을 읽고,
목록(영어) 이름이 아라비아 숫자·로마 숫자(I, II, ... XXXIX)·영어 숫자 낱말(One, Two, ...)로 끝나면 그 값을 읽어서
'숫자만 다른 형제 선박'(CY Interocean I / II / III 등)을 가려낸다.

공개 함수
  roman_value(tok)                -> int | None        'XIV' -> 14 (I, V, X 로만 된 올바른 로마 숫자, 1~39)
  parse_english(name)             -> (값|None, 종류)    종류: K_DIGIT / K_ROMAN / K_WORD / K_LEAD / K_NONE
  parse_hangul(name)              -> (값|None, 종류)
  tail_number_english(name)       -> int | None
  normalize_hangul_query(name)    -> str               '... 투' -> '... 2' (방법 V4: 질문 이름을 숫자로 통일)
  unify_catalog(cat, ct)          -> Catalog 얕은 사본  목록 숫자열에 로마 숫자 꼬리 값을 넣은 것 (방법 V4)
  tail_number_hangul(name)        -> int | None
  split_english(name)             -> (뿌리 글자, 값|None, 종류)   형제 묶음 찾기용(꼬리 숫자를 뗀 이름)
  CatalogTails.from_catalog(cat)  목록 전체에 대해 한 번만 만드는 배열(값, 종류, 통일 숫자열 번호)
  query_info(name)                -> QueryTail(val, kind, ustr)   줄마다 한 번 계산
  tail_columns(ct, ci, q)         -> (후보 수 x TAIL_NCOL) float32   '추가 특징 열'(방법 V1)
  recommended_K(q)                -> 100 또는 300  숫자 낱말 질문이면 후보 풀을 넓힌다
  patch_dig(X, ct, ci, q)         -> X'  기존 숫자 특징 6열(+s1)을 '로마숫자·숫자낱말까지 숫자로 통일한' 값으로 바꾼 사본(방법 V2)

종류 코드: 0=없음, 1=이름 끝 아라비아 숫자, 2=이름 끝 로마 숫자, 3=이름 끝 숫자 낱말, 4=앞쪽 번호('제2', 'No. 2', 맨 앞 숫자)
기본값(한 줄 안의 계산만 쓴다. 줄끼리 주고받는 정보 없음).
"""
import re
import unicodedata
from collections import namedtuple

import numpy as np

K_NONE, K_DIGIT, K_ROMAN, K_WORD, K_LEAD = 0, 1, 2, 3, 4

# ---------------------------------------------------------------- 숫자 낱말
# 영어 숫자를 한글로 적은 표준 외래어 표기만 넣었다(train 에서는 '투' 하나만 실제로 나왔다 → 나머지는 표준 표기이므로 넣은 것).
# '하나','둘','셋' 같은 고유어, '일','이','삼' 같은 한자어 숫자는 일부러 뺐다
# ('하나' 는 train 에서 Hana 라는 이름으로 8번 넘게 쓰였고, '삼부'(Sambu) 처럼 숫자 아닌 이름과 겹친다).
KO_NUMBER_WORDS = {
    "원": 1, "투": 2, "쓰리": 3, "스리": 3, "포": 4, "파이브": 5, "식스": 6, "세븐": 7, "에이트": 8, "나인": 9, "텐": 10,
    "일레븐": 11, "트웰브": 12,
}
# 붙여 쓴 꼴('...식스')은 2음절 이상 낱말만 허용(한 음절 '원','투','포','텐' 은 다른 낱말의 일부일 수 있어 띄어 쓴 낱말일 때만)
_GLUED = sorted([w for w in KO_NUMBER_WORDS if len(w) >= 2], key=len, reverse=True)
EN_NUMBER_WORDS = {"ONE": 1, "TWO": 2, "THREE": 3, "FOUR": 4, "FIVE": 5, "SIX": 6, "SEVEN": 7, "EIGHT": 8, "NINE": 9,
                   "TEN": 10, "ELEVEN": 11, "TWELVE": 12}

_ROMAN_OK = re.compile(r"^X{0,3}(?:IX|IV|V?I{0,3})$")
_RV = {"I": 1, "V": 5, "X": 10}


def roman_value(tok):
    """대문자 I,V,X 로만 된 올바른 로마 숫자(1~39)면 값, 아니면 None.  (L,C,D,M 은 글자일 가능성이 커서 뺐다: 'Tina C', 'Star M')"""
    if not tok or not _ROMAN_OK.match(tok):
        return None
    tot = 0
    for i, ch in enumerate(tok):
        v = _RV[ch]
        tot += -v if (i + 1 < len(tok) and _RV[tok[i + 1]] > v) else v
    return tot


# ---------------------------------------------------------------- 영어(목록) 이름
_EN_TAIL_DIGITS = re.compile(r"(?:\b[Nn][Oo]\.?\s*#?\s*)?(\d{1,6})$")
_EN_TAIL_ROMAN = re.compile(r"[\s\-_./(]([IVX]{1,6})$")
_EN_LEAD_NO = re.compile(r"^(?:NO\.?|NUMBER)\s*#?\s*(\d{1,6})", re.I)
_EN_LEAD_DIGITS = re.compile(r"^(\d{1,6})(?!\d)")
_EN_SPLIT = re.compile(r"[\s\-_]+")


def _en_clean(name):
    return unicodedata.normalize("NFKC", "" if name is None else str(name)).strip().rstrip(" .,;)")


def split_english(name):
    """영어 이름 -> (꼬리 숫자를 뗀 이름, 값|None, 종류).  뗄 꼬리가 없으면 이름 그대로."""
    s = _en_clean(name)
    if not s:
        return "", None, K_NONE
    m = _EN_TAIL_DIGITS.search(s)
    if m:
        return s[:m.start()].rstrip(" -_./(#"), int(m.group(1)), K_DIGIT
    m = _EN_TAIL_ROMAN.search(s)
    if m:
        v = roman_value(m.group(1))
        if v:
            return s[:m.start(1)].rstrip(" -_./("), v, K_ROMAN
    toks = _EN_SPLIT.split(s)
    if len(toks) >= 2 and toks[-1].upper() in EN_NUMBER_WORDS:
        return s[:len(s) - len(toks[-1])].rstrip(" -_"), EN_NUMBER_WORDS[toks[-1].upper()], K_WORD
    m = _EN_LEAD_NO.match(s) or _EN_LEAD_DIGITS.match(s)
    if m:
        return s[m.end():].lstrip(" -_./"), int(m.group(1)), K_LEAD
    return s, None, K_NONE


def parse_english(name):
    _, v, k = split_english(name)
    return v, k


def tail_number_english(name):
    v, k = parse_english(name)
    return v if k in (K_DIGIT, K_ROMAN, K_WORD) else None


# ---------------------------------------------------------------- 한글 이름
_KO_TAIL_DIGITS = re.compile(r"(\d{1,6})\s*호?$")
_KO_TAIL_ROMAN = re.compile(r"(?<![A-Za-z])([IVX]{1,6})$")
_KO_LEAD_JE = re.compile(r"제\s*(\d{1,6})")
_KO_LEAD_DIGITS = re.compile(r"^(\d{1,6})(?!\d)")


def _ko_clean(name):
    return unicodedata.normalize("NFKC", "" if name is None else str(name)).strip()


def split_hangul(name):
    """한글 이름 -> (꼬리를 뗀 이름, 값|None, 종류).  우선순위: 끝 숫자 > 끝 로마 숫자 > 끝 숫자 낱말 > 앞쪽 번호('제N', 맨 앞 숫자).
    끝 숫자(종류 1)와 앞쪽 번호(종류 4)는 이름을 자르지 않는다(꼬리를 뗀 이름 = 정리한 이름 그대로)."""
    t = _ko_clean(name)
    if not t:
        return t, None, K_NONE
    m = _KO_TAIL_DIGITS.search(t)
    if m:
        return t, int(m.group(1)), K_DIGIT
    m = _KO_TAIL_ROMAN.search(t)
    if m:
        v = roman_value(m.group(1))
        if v:
            return t[:m.start(1)].rstrip(), v, K_ROMAN
    toks = t.split()
    last = toks[-1] if toks else ""
    if len(toks) >= 2 and last in KO_NUMBER_WORDS:
        return t[:len(t) - len(last)].rstrip(), KO_NUMBER_WORDS[last], K_WORD
    for w in _GLUED:
        if len(last) >= len(w) + 2 and last.endswith(w):
            return t[:len(t) - len(w)].rstrip(), KO_NUMBER_WORDS[w], K_WORD
    m = _KO_LEAD_JE.search(t) or _KO_LEAD_DIGITS.match(t)
    if m:
        return t, int(m.group(1)), K_LEAD
    return t, None, K_NONE


def parse_hangul(name):
    """한글(가끔 영어·숫자가 섞인) 이름 -> (값|None, 종류)"""
    _, v, k = split_hangul(name)
    return v, k


def normalize_hangul_query(name):
    """이름 끝의 숫자 낱말('투','쓰리',...)이나 라틴 로마 숫자('II')를 아라비아 숫자로 바꾼 이름('... 투' -> '... 2').
    이렇게 하면 기존 소리 뼈대·음절 수·낱말 수·숫자 특징이 숫자 낱말 때문에 틀어지지 않고 '숫자로 적은 줄'과 똑같이 계산된다.
    그 밖의 이름은 그대로(문자열 같음)."""
    stem, v, k = split_hangul(name)
    if v is not None and k in (K_WORD, K_ROMAN):
        return (stem + " " + str(v)).strip()
    return name


def tail_number_hangul(name):
    v, k = parse_hangul(name)
    return v if k in (K_DIGIT, K_ROMAN, K_WORD) else None


def hangul_digits(name):
    """제출용 matcher.hangul_info 와 같은 방식으로 뽑은 숫자 덩어리 목록"""
    return re.findall(r"\d+", _ko_clean(name))


# ---------------------------------------------------------------- 목록 전체(한 번만 계산)
class CatalogTails:
    """목록의 이름마다: 꼬리 숫자 값(없으면 -1), 종류, '통일 숫자열'(기존 숫자열 + 로마 숫자·낱말 꼬리의 값) 번호."""

    def __init__(self, names, base_dstrs):
        n = len(names)
        self.n = n
        self.val = np.full(n, -1, dtype=np.int64)
        self.kind = np.zeros(n, dtype=np.int8)
        ustr = []
        for i, nm in enumerate(names):
            v, k = parse_english(nm)
            if v is not None:
                self.val[i] = v
                self.kind[i] = k
            b = base_dstrs[i]
            if v is not None and k in (K_ROMAN, K_WORD):
                b = (b + "|" if b else "") + str(v)
            ustr.append(b)
        self.udstr_id = {}
        self.udig_ids = np.array([self.udstr_id.setdefault(s, len(self.udstr_id)) for s in ustr], dtype=np.int64)
        self.u_empty_id = self.udstr_id.get("", -2)

    @classmethod
    def from_catalog(cls, cat):
        """matcher.Catalog 객체에서 만든다(cat.names, cat.dstr_id, cat.dig_ids 를 읽기만 한다)."""
        inv = {v: k for k, v in cat.dstr_id.items()}
        base = [inv[int(i)] for i in cat.dig_ids]
        return cls(cat.names, base)


def unify_catalog(cat, ct):
    """한글 줄 계산에만 쓰는 '숫자 통일' 목록 사본: 로마 숫자·영어 숫자 낱말 꼬리의 값이 숫자열에 들어간다.
    matcher.Catalog 의 얕은 사본이라 큰 배열은 공유하고, 숫자열 3개(dstr_id, dig_ids, empty_id)만 바꾼다.
    (영어 이름 줄 쪽 계산은 원래 목록을 그대로 쓴다)"""
    import copy
    c2 = copy.copy(cat)
    c2.dstr_id = ct.udstr_id
    c2.dig_ids = ct.udig_ids
    c2.empty_id = ct.u_empty_id
    return c2


QueryTail = namedtuple("QueryTail", "val kind ustr")


def query_info(name):
    """한글 이름 한 줄 -> QueryTail(꼬리 값(없으면 -1), 종류, 통일 숫자열)"""
    v, k = parse_hangul(name)
    digs = hangul_digits(name)
    if v is not None and k in (K_ROMAN, K_WORD):
        digs = digs + [str(v)]
    return QueryTail(-1 if v is None else int(v), k, "|".join(digs))


# ---------------------------------------------------------------- 특징 열
TAIL_FEATS = ["tn_match", "tn_conflict", "tn_q_only", "tn_c_only", "tn_match_nd", "tn_conflict_nd", "tn_q_only_nd"]
TAIL_NCOL = len(TAIL_FEATS)


def tail_columns(ct, ci, q, nd_cols=True):
    """후보 번호 배열 ci 와 줄의 QueryTail q -> (len(ci) x 7) float32.
    tn_match    : 질문 꼬리 숫자와 후보 꼬리 숫자가 둘 다 있고 같다
    tn_conflict : 둘 다 있고 다르다
    tn_q_only   : 질문에만 있다 (후보 이름에는 끝 숫자가 없다)
    tn_c_only   : 후보에만 있다 (질문에는 끝 숫자가 없다)  <- 로마 숫자 형제를 걸러내는 열
    *_nd        : 질문 꼬리가 '낱말 또는 로마 숫자'인 줄에서만 켜지는 같은 열(아라비아 숫자 줄과 가중치를 따로 배우게 함)
    꼬리 값은 '이름 끝' 값과 '앞쪽 번호'(제N·No. N)를 한 칸으로 합친 값이다(종류 4 포함)."""
    cv = ct.val[ci]
    qv = q.val
    n = len(ci)
    hasq = qv >= 0
    hasc = cv >= 0
    if hasq:
        match = hasc & (cv == qv)
        conflict = hasc & (cv != qv)
        q_only = ~hasc
        c_only = np.zeros(n, dtype=bool)
    else:
        match = conflict = q_only = np.zeros(n, dtype=bool)
        c_only = hasc
    nd = 1.0 if q.kind in (K_ROMAN, K_WORD) else 0.0
    cols = [match, conflict, q_only, c_only, match * nd, conflict * nd, q_only * nd]
    return np.column_stack(cols).astype(np.float32)


def recommended_K(q, base_K=100, wide_K=300):
    """질문 끝이 숫자 낱말/라틴 로마 숫자이면 후보 풀을 넓힌다(제출용 hangul_features(..., K=...)에 넘길 값).
    이유: 소리 뼈대에 낱말 글자가 들어가고 목록 쪽 로마 숫자는 숫자열에 없어서, 제출용 1차 걸러내기(s1 상위 K개)가
    정답 배를 풀에서 떨어뜨릴 수 있다(낱말 변환 가짜 줄 44줄 중 9줄에서 실제로 일어남). 나머지 줄은 base_K 그대로."""
    return wide_K if q.kind in (K_WORD, K_ROMAN) else base_K


# 기존 38개 한글 특징(matcher.H_FEATS)에서의 열 위치: dig_eq 16 ... dig_conflict 21, s1 33
DIG_EQ, DIG_Q, DIG_C, DIG_EXTRA, DIG_MISSING, DIG_CONFLICT, S1_COL = 16, 17, 18, 19, 20, 21, 33


def patch_dig(X, ct, ci, q):
    """기존 숫자 특징 6열(dig_*)과 s1(= ... + 0.15*(dig_eq 아님))을 '통일 숫자열' 기준으로 다시 계산한 사본을 돌려준다.
    질문이 숫자 낱말('투')로 끝나면 숫자열에 그 값을 붙이고, 후보가 로마 숫자로 끝나면 숫자열에 그 값을 붙인다.
    그 밖의 경우 값은 원래와 똑같다 → 새 모수를 배울 필요가 없고, 아라비아 숫자 줄에서 배운 무게가 그대로 적용된다."""
    X = X.copy()
    ids = ct.udig_ids[ci]
    qid = ct.udstr_id.get(q.ustr, -1)
    eq = ids == qid
    qd = 1.0 if q.ustr else 0.0
    cd = (ids != ct.u_empty_id)
    old_eq = X[:, DIG_EQ]
    X[:, S1_COL] += 0.15 * (old_eq - eq)
    X[:, DIG_EQ] = eq
    X[:, DIG_Q] = qd
    X[:, DIG_C] = cd
    X[:, DIG_EXTRA] = cd & (qd == 0)
    X[:, DIG_MISSING] = (~cd) & (qd > 0)
    X[:, DIG_CONFLICT] = cd & (qd > 0) & (~eq)
    return X
