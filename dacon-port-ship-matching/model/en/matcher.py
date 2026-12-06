# -*- coding: utf-8 -*-
"""항만 선박 매칭 모듈 (제출용). numpy 와 파이썬 기본 기능만 쓴다.

- 한글 이름 줄: 한글 이름을 '소리 뼈대'로 바꿔 영어 이름과 비교한다(국제 총톤수 ±10% 안의 배가 후보).
  이름 뼈대 거리, 총톤수 차이, 음절 수, 숫자 일치 등 특징 38개를 학습된 선형 점수로 합쳐 가장 높은 배를 고른다.
- 그 밖(영어 등) 줄: 철자 거리(오타는 거의 글자 1~2개 차이)와 총톤수 차이 등으로 같은 방식으로 고른다.
- 학습 결과는 params.json(숫자)에 있고, 이 파일은 그 숫자로 점수만 계산한다. 학습 때 쓴 계산과 같은 코드를 그대로 쓴다.

[v3a 변경] 한글 이름 줄에만 '끝 숫자(숫자 낱말)' 특징을 더했다(같은 폴더의 tailnum.py, 모수 파일의 한글 블록에 "tail": true 가 있을 때만 켜진다).
  - 한글 이름 끝의 숫자·로마 숫자·숫자 낱말('투', '쓰리'...)을 읽어서 목록 이름의 끝 숫자(아라비아·로마·영어 낱말)와 같은 '값'으로 비교한다.
  - 기존 숫자 특징 6열과 1차 점수(s1)를 그 값으로 통일한 사본으로 바꾸고, 끝 숫자 열 4개를 뒤에 붙인다(44 -> 48특징).
  - 질문이 숫자 낱말/로마 숫자로 끝나면 후보 풀을 100 -> 300 으로 넓힌다.
  - 영어(그 밖) 이름 줄과 호출부호 조회, 모수 파일을 읽는 방법은 v2 와 똑같다.

[v3c 변경] 한글 이름 줄에만 '한글 소리 학습(잡음 통로)' 특징 5개를 더했다(같은 폴더의 chan.py, 모수 파일의 한글 블록에 "chan": true 와 "ch_cols" 가 있을 때만 켜진다).
  - train 의 (한글 이름, 영어 이름) 정답 쌍에서 '영어 글자가 한글 소리로 어떻게 적히는가'를 EM 으로 배운 확률표(모수 파일의 "chan" 항목)로,
    후보 영어 이름마다 '질문 한글 이름이 나올 로그 확률'을 계산해 후보 풀 안의 상대값 5열을 뒤에 붙인다(48 -> 53특징).
  - 영어(그 밖) 이름 줄, 호출부호 조회, 총톤수 없는 한글 줄의 비상 방법, 모수 파일을 읽는 방법은 v3a 와 똑같다.

[v3e 변경] 영어(그 밖) 이름 줄에만 '개명(이름이 바뀐 배) 구제'를 더했다(같은 폴더의 rename_rescue.py, 모수 파일 맨 위에 "rescue" 블록이 있을 때만 켜진다).
  - 기본 후보 60척 안에 철자 거리(OSA) 2 이하인 배가 하나도 없고, 기본 방식의 1등 후보 확률도 0.5 이하일 때만 작동한다. 그때만 후보를 넓히고
    (총톤수가 거의 같은 배, 기록 낱말을 이름에 가진 배) 18개 특징 선형 점수로 다시 고른다. 작동하지 않는 줄(전체의 약 0.1% 이하만 작동)은 기본 방식의 답이 한 글자도 안 바뀐다.
  - 한글 이름 줄, 호출부호 조회, 모수 파일을 읽는 방법은 v3c 와 똑같다. "rescue" 블록이 없는 모수는 v3c 와 똑같이 동작한다.

[v3h 변경 - 속도 개선만, 답은 v3f 와 같게 유지] 숫자(특징 값)가 한 비트도 달라지지 않는 계산만 바꿨다. 줄과 줄 사이에 기억하는 값은 없다.
1) 목록(카탈로그)을 읽을 때 모든 배의 소리 뼈대를 미리 만들지 않고, 한글 줄이 실제로 필요로 하는 후보만 그때그때 만든다(캐시).
   낱말 단위로 결과를 기억해 같은 낱말은 한 번만 계산한다. 이 캐시는 목록·낱말 자체의 값일 뿐 시험 줄에 따라 달라지지 않는다.
2) 글자 수 행렬·정규화 이름은 한 번에(벡터로) 만든다.
3) 철자 거리(OSA)는 비트 병렬 방식으로 계산(값은 원본 동적계획과 같다).
4) 소리 뼈대 거리(batch_distance)는 같은 덧셈·비교 순서를 지키면서 호출 횟수와 계산량을 줄였다(비트까지 같은 값).
5) 영어 줄의 글자 수 차이(L1)는 정수 식(이름길이 + 질문길이 - 2 * 합(min))으로 계산한다(정확히 같은 정수).

[v3i 변경 - 한글 줄의 총톤수가 이상하거나 없는 경우에 대한 보험. 총톤수가 정상인 줄의 답은 v3h 와 같게 유지] 영어 줄·호출부호·구제 코드는 한 글자도 안 바꿨다.
1) 한글 후보 창을 국제 총톤수 ±10% 에서 ±20% 로 넓혔다. 코드는 그대로이고 모수 파일의 hangul.window 값만 0.10 -> 0.20 이다(영어 창은 0.10 그대로).
   총톤수 두 칸이 목록 값에서 10% 넘게 어긋난 줄도 정답이 후보에 들어오게 하려는 것이다.
2) 한글 줄의 총톤수가 둘 다 없을 때 기존 비상 방법(_hangul_name_only: 이름 거리 최소, 동점이면 번호 앞쪽) 대신, 이름 소리 뼈대 거리로 뽑은 후보 200개를
   선종·국적·입항 연도 단서까지 합친 선형 점수로 다시 고른다(hangul_nogt_features, Matcher._hangul_nogt). 모수 파일에 "hangul_nogt" 블록이 있을 때만 켜지고,
   블록이 없으면 v3h 와 똑같이 비상 방법을 쓴다. 블록의 특징 이름·개수·상수가 코드와 어긋나면 시작에서 ValueError 로 멈춘다. 이 경로에서 오류가 나면 비상 방법의 답을 쓴다.
"""
import bisect
import json
import os
import re
import sys
import unicodedata

import numpy as np

try:
    import tailnum  # 끝 숫자 특징 모듈(같은 model 폴더)
except ImportError:  # model 폴더가 import 경로에 없을 때를 대비
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import tailnum

try:
    import chan  # v3c: 한글 소리 학습(잡음 통로) 특징 모듈(같은 model 폴더)
except ImportError:  # model 폴더가 import 경로에 없을 때를 대비
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import chan

try:
    import rename_rescue  # v3e: 영어(그 밖) 이름 줄의 개명 구제 모듈(같은 model 폴더)
except ImportError:  # model 폴더가 import 경로에 없을 때를 대비
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import rename_rescue

try:
    import wordx  # v4a: 낱말 단위 후보·특징 모듈(같은 model 폴더)
except ImportError:  # model 폴더가 import 경로에 없을 때를 대비
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import wordx

# ================================================================ 소리 뼈대 (한글 ↔ 영어)
CLASSES = "KTPSJHLNMQGRZOaeiou"
CIDX = {c: i for i, c in enumerate(CLASSES)}
NC = len(CLASSES)
PAD = NC  # 채우기 번호

_CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_CHO_CLASS = {"ㄱ": "K", "ㄲ": "K", "ㄴ": "N", "ㄷ": "T", "ㄸ": "T", "ㄹ": "L", "ㅁ": "M", "ㅂ": "P", "ㅃ": "P",
              "ㅅ": "S", "ㅆ": "S", "ㅇ": "", "ㅈ": "J", "ㅉ": "J", "ㅊ": "J", "ㅋ": "K", "ㅌ": "T", "ㅍ": "P", "ㅎ": "H"}
_JONG = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ",
         "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
_JONG_CLASS = {"": "", "ㄱ": "K", "ㄲ": "K", "ㄳ": "K", "ㄴ": "N", "ㄵ": "N", "ㄶ": "N", "ㄷ": "T", "ㄹ": "L", "ㄺ": "K",
               "ㄻ": "M", "ㄼ": "L", "ㄽ": "L", "ㄾ": "L", "ㄿ": "P", "ㅀ": "L", "ㅁ": "M", "ㅂ": "P", "ㅄ": "P",
               "ㅅ": "S", "ㅆ": "S", "ㅇ": "N", "ㅈ": "J", "ㅊ": "J", "ㅋ": "K", "ㅌ": "T", "ㅍ": "P", "ㅎ": "H"}
_JUNG_CLASS = ["a", "e", "a", "e", "e", "e", "e", "e", "o", "a", "e", "e", "o", "u", "o", "e", "i", "u", "", "i", "i"]


def is_hangul(s):
    return isinstance(s, str) and any("가" <= ch <= "힣" for ch in s)


def _hangul_syllables_key(text, cv=False):
    out = []
    for ch in text:
        o = ord(ch)
        if 0xAC00 <= o <= 0xD7A3:
            s = o - 0xAC00
            cho, rest = divmod(s, 21 * 28)
            jung, jong = divmod(rest, 28)
            out.append(_CHO_CLASS[_CHO[cho]])
            if cv:
                out.append(_JUNG_CLASS[jung])
            out.append(_JONG_CLASS[_JONG[jong]])
    return "".join(out)


_VOWELS = set("AEIOUY")
_LETTER_NAME = {
    "A": "", "B": "P", "C": "S", "D": "T", "E": "", "F": "P", "G": "J", "H": "J", "I": "", "J": "J", "K": "K",
    "L": "L", "M": "M", "N": "N", "O": "", "P": "P", "Q": "K", "R": "L", "S": "S", "T": "T", "U": "", "V": "P",
    "W": "TPL", "X": "KS", "Y": "", "Z": "JT",
}
_LETTER_NAME_CV = {
    "A": "ei", "B": "Pi", "C": "Si", "D": "Ti", "E": "i", "F": "eP", "G": "Ji", "H": "eiJi", "I": "ai", "J": "Jei",
    "K": "Kei", "L": "eL", "M": "eM", "N": "eN", "O": "o", "P": "Pi", "Q": "Kiu", "R": "aL", "S": "eS", "T": "Ti",
    "U": "iu", "V": "Pi", "W": "uTPLiu", "X": "eKS", "Y": "ai", "Z": "JeT",
}
_LETTER_SYL = {"A": 2, "B": 1, "C": 1, "D": 1, "E": 1, "F": 2, "G": 1, "H": 3, "I": 2, "J": 2, "K": 2, "L": 1, "M": 1,
               "N": 1, "O": 1, "P": 1, "Q": 1, "R": 1, "S": 2, "T": 1, "U": 1, "V": 2, "W": 3, "X": 2, "Y": 2, "Z": 2}
_ROMAN = {"II", "III", "IV", "VI", "VII", "VIII", "IX"}


def _phon_word(w, vowels=False):
    """영어 낱말(대문자 알파벳) → 소리 뼈대. vowels=True 이면 모음(a e i o u)도 함께."""
    w = re.sub(r"(.)\1+", r"\1", w)
    w = w.replace("TION", "SHON").replace("SION", "SHON").replace("CIAL", "SHAL").replace("TIAL", "SHAL")
    n = len(w)
    i = 0
    out = []
    while i < n:
        c = w[i]
        two = w[i:i + 2]
        three = w[i:i + 3]
        nxt = w[i + 1] if i + 1 < n else ""
        if three == "TCH":
            out.append("J"); i += 3; continue
        if three == "SCH":
            out += ["S", "K"]; i += 3; continue
        if three == "DGE":
            out.append("J"); i += 3; continue
        if two == "DG":
            out.append("J"); i += 2; continue
        if two == "CH":
            out.append("Q"); i += 2; continue
        if two == "SH":
            out.append("S"); i += 2; continue
        if two == "TH":
            out.append("R"); i += 2; continue
        if two == "PH":
            out.append("P"); i += 2; continue
        if two == "CK":
            out.append("K"); i += 2; continue
        if two == "GH":
            if i == 0:
                out.append("K")
            i += 2; continue
        if two == "QU":
            out.append("K"); i += 2; continue
        if two == "ZH":
            out.append("J"); i += 2; continue
        if i == 0 and two == "KN":
            out.append("O"); i += 1; continue
        if i == 0 and two == "WR":
            i += 1; continue
        if i == 0 and two == "TS":
            out.append("J"); i += 2; continue
        if two == "NG":
            out.append("N")
            if i + 2 < n and w[i + 2] in _VOWELS:
                i += 1
            else:
                i += 2
            continue
        if c == "C":
            out.append("S" if nxt and nxt in "EIY" else "K")
        elif c == "G":
            out.append("G" if nxt and nxt in "EIY" else "K")
        elif c == "X":
            out += ["S"] if i == 0 else ["K", "S"]
        elif c == "Z":
            out.append("Z")
        elif c == "J":
            out.append("J")
        elif c in "QK":
            out.append("K")
        elif c == "S":
            out.append("S")
        elif c in "TD":
            out.append("T")
        elif c in "BPFV":
            out.append("P")
        elif c in "LR":
            out.append("L")
        elif c == "M":
            out.append("M")
        elif c == "N":
            out.append("N")
        elif c == "H":
            out.append("H")
        elif vowels:
            if c in "AEIOU":
                if not (c == "E" and i == n - 1 and n > 2 and w[i - 1] not in _VOWELS):
                    out.append(c.lower())
            elif c == "Y" and i > 0:
                out.append("i")
        i += 1
    return "".join(out)


def _spell_word(w, vowels=False):
    table = _LETTER_NAME_CV if vowels else _LETTER_NAME
    return "".join(table.get(ch, "") for ch in w)


def _syl_phon(w):
    g = len(re.findall(r"[AEIOUY]+", w))
    if g > 1 and w.endswith("E") and not w.endswith(("EE", "LE")):
        g -= 1
    return max(g, 1) if w else 0


def english_info(name):
    """영어 이름 → dict(keys, cvs, digits, syl, nwords). keys/cvs 는 후보 1~2개(약자를 글자 이름으로 읽는 경우 포함)."""
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"\b[Nn][Oo]\.?\s*(\d+)", r"\1", s)
    digits = re.findall(r"\d+", s)
    toks = re.findall(r"[A-Za-z]+", s)
    mixed = any(ch.islower() for ch in s) and any(ch.isupper() for ch in s)
    k1, k2, c1, c2 = [], [], [], []
    syl = 0
    nwords = 0
    for tok in toks:
        up = tok.upper()
        if tok.isupper() and up in _ROMAN:
            continue
        nwords += 1
        no_vowel = not any(ch in "AEIOU" for ch in up)
        is_abbr = tok.isupper() and 2 <= len(tok) <= 5
        spell1 = is_abbr and no_vowel
        spell2 = is_abbr and (mixed or no_vowel)
        k1.append(_spell_word(up) if spell1 else _phon_word(up))
        k2.append(_spell_word(up) if spell2 else _phon_word(up))
        c1.append(_spell_word(up, True) if spell1 else _phon_word(up, True))
        c2.append(_spell_word(up, True) if spell2 else _phon_word(up, True))
        syl += sum(_LETTER_SYL.get(ch, 1) for ch in up) if spell1 else _syl_phon(up)
    a, b = "".join(k1), "".join(k2)
    ca, cb = "".join(c1), "".join(c2)
    if a == b:
        return dict(keys=[a], cvs=[ca], digits=digits, syl=syl, nwords=nwords)
    return dict(keys=[a, b], cvs=[ca, cb], digits=digits, syl=syl, nwords=nwords)


# ---- english_info 와 같은 값을 더 싸게 얻는 도우미 (목록 이름에 쓴다)
_NO_RE = re.compile(r"\b[Nn][Oo]\.?\s*(\d+)")
_TOK_RE = re.compile(r"[A-Za-z]+")
_DIG_RE = re.compile(r"\d+")
_DEL_LOWER = {c: None for c in range(97, 123)}  # 소문자(모음) 지우기
_TOK_CACHE = {}  # 낱말(원래 대소문자 그대로) -> 낱말만으로 정해지는 값들. 시험 줄과 무관한 순수 함수의 기억.


def _tok_entry(tok):
    """낱말 하나의 값: None(로마 숫자라 건너뜀) 또는 (약자?, 모음없음?, 자음뼈대, 모음포함뼈대, 글자읽기뼈대, 글자읽기모음포함, 음절(소리), 음절(글자읽기)).
    자음 뼈대는 모음 포함 뼈대에서 소문자만 지운 것과 같다(_phon_word 의 분기가 vowels 와 무관하게 자음을 정하므로)."""
    up = tok.upper()
    isup = tok.isupper()
    if isup and up in _ROMAN:
        e = None
    else:
        no_vowel = not any(ch in "AEIOU" for ch in up)
        abbr = isup and 2 <= len(tok) <= 5
        cv = _phon_word(up, True)
        kc = cv.translate(_DEL_LOWER)
        if abbr:
            e = (True, no_vowel, kc, cv, _spell_word(up), _spell_word(up, True), _syl_phon(up),
                 sum(_LETTER_SYL.get(ch, 1) for ch in up))
        else:
            e = (False, no_vowel, kc, cv, None, None, _syl_phon(up), 0)
    _TOK_CACHE[tok] = e
    return e


def _prep_text(name):
    """english_info 의 앞부분: NFKD·결합문자 제거·'No.' 정리. ASCII 글은 NFKD 가 그대로라 건너뛴다."""
    if name.isascii():
        return _NO_RE.sub(r"\1", name)
    s = unicodedata.normalize("NFKD", name)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return _NO_RE.sub(r"\1", s)


def _is_mixed(s):
    if s.isascii():
        return s != s.upper() and s != s.lower()
    return any(ch.islower() for ch in s) and any(ch.isupper() for ch in s)


def _name_info(name):
    """english_info(name) 과 같은 값: (자음뼈대1, 자음뼈대2, 모음포함1, 모음포함2, 음절, 낱말수).
    (원본처럼 자음뼈대1 == 자음뼈대2 이면 모음포함2 는 모음포함1 과 같게 둔다.)"""
    s = _prep_text(name)
    k1 = []
    k2 = []
    c1 = []
    c2 = []
    syl = 0
    nw = 0
    mixed = None
    for tok in _TOK_RE.findall(s):
        e = _TOK_CACHE.get(tok, False)
        if e is False:
            e = _tok_entry(tok)
        if e is None:
            continue
        nw += 1
        abbr, no_vowel, kc, cv, sc, sv, syl_ph, syl_sp = e
        if abbr:
            if mixed is None:
                mixed = _is_mixed(s)
            sp2 = mixed or no_vowel
            if no_vowel:
                k1.append(sc)
                c1.append(sv)
                syl += syl_sp
            else:
                k1.append(kc)
                c1.append(cv)
                syl += syl_ph
            if sp2:
                k2.append(sc)
                c2.append(sv)
            else:
                k2.append(kc)
                c2.append(cv)
        else:
            k1.append(kc)
            k2.append(kc)
            c1.append(cv)
            c2.append(cv)
            syl += syl_ph
    a, b = "".join(k1), "".join(k2)
    ca = "".join(c1)
    cb = ca if a == b else "".join(c2)
    return a, b, ca, cb, syl, nw


def _name_digits(name):
    """english_info(name)["digits"] 와 같은 값"""
    return _DIG_RE.findall(_prep_text(name))


def hangul_info(name):
    """한글(또는 한글+영어 섞인) 이름 → dict(key, cv, digits, syl, nwords)"""
    t = unicodedata.normalize("NFKC", str(name))
    t = re.sub(r"^\s*제\s*(\d+)", r"\1 ", t)
    digits = re.findall(r"\d+", t)
    out, outcv = [], []
    syl = 0
    for m in re.finditer(r"[가-힣]+|[A-Za-z]+", t):
        piece = m.group(0)
        if "가" <= piece[0] <= "힣":
            out.append(_hangul_syllables_key(piece))
            outcv.append(_hangul_syllables_key(piece, cv=True))
            syl += len(piece)
        else:
            info = english_info(piece)
            out.append(info["keys"][-1])
            outcv.append(info["cvs"][-1])
            syl += info["syl"]
    stripped = t.strip()
    if len(re.findall(r"[가-힣]", stripped)) >= 3 and re.search(r"호\d*\s*$", stripped):
        syl -= 1
    nwords = len([w for w in re.split(r"\s+", re.sub(r"\d+", " ", t).strip()) if w])
    return dict(key="".join(out), cv="".join(outcv), digits=digits, syl=syl, nwords=nwords)


def default_costs():
    """편집 거리 비용. sub[a][b](질문=한글 쪽 글자 a, 후보=영어 쪽 글자 b), dele[a], ins[b]"""
    sub = np.ones((NC + 1, NC + 1), dtype=np.float64)
    for i in range(NC + 1):
        sub[i, i] = 0.0
    pairs = {("S", "J"): 0.5, ("K", "J"): 0.6, ("T", "S"): 0.6, ("T", "J"): 0.6, ("K", "S"): 0.7,
             ("N", "M"): 0.8, ("L", "N"): 0.8, ("H", "K"): 0.8, ("H", "S"): 0.8, ("H", "J"): 0.8}
    for (a, b), v in pairs.items():
        sub[CIDX[a], CIDX[b]] = v
        sub[CIDX[b], CIDX[a]] = v
    for a, b, v in [("J", "Q", 0.0), ("K", "Q", 0.0), ("S", "Q", 0.8), ("J", "G", 0.0), ("K", "G", 0.3),
                    ("T", "R", 0.0), ("S", "R", 0.2), ("J", "Z", 0.0), ("S", "Z", 0.0), ("K", "O", 0.0)]:
        sub[CIDX[a], CIDX[b]] = v
    for v1 in "aeiou":
        for v2 in "aeiou":
            if v1 != v2:
                sub[CIDX[v1], CIDX[v2]] = 0.3
    for v1, v2, v in [("a", "e", 0.2), ("o", "u", 0.2), ("e", "i", 0.25), ("a", "o", 0.25)]:
        sub[CIDX[v1], CIDX[v2]] = v
        sub[CIDX[v2], CIDX[v1]] = v
    cost = {"L": 0.35, "H": 0.35, "N": 0.6, "K": 0.7, "T": 0.7, "P": 0.8, "S": 0.7, "J": 0.8, "M": 0.9,
            "Q": 0.8, "G": 0.7, "R": 0.7, "Z": 0.7, "O": 0.1, "a": 0.15, "e": 0.15, "i": 0.15, "o": 0.15, "u": 0.15}
    gap = np.zeros(NC + 1, dtype=np.float64)
    for c, v in cost.items():
        gap[CIDX[c]] = v
    return sub, gap.copy(), gap.copy()


_CODE_LUT = np.full(256, 255, dtype=np.uint8)
for _c, _i in CIDX.items():
    _CODE_LUT[ord(_c)] = _i


def encode(keys, lmax=40):
    """뼈대 문자열 목록 → (정수 행렬 n×lmax, 길이 배열). 한 번에(벡터로) 채운다."""
    n = len(keys)
    mat = np.full((n, lmax), PAD, dtype=np.int8)
    lens = np.zeros(n, dtype=np.int32)
    if n == 0:
        return mat, lens
    ks = [k[:lmax] for k in keys]
    lens[:] = np.fromiter(map(len, ks), dtype=np.int32, count=n)
    tot = int(lens.sum())
    if tot:
        codes = _CODE_LUT[np.frombuffer("".join(ks).encode("ascii"), dtype=np.uint8)]
        rows = np.repeat(np.arange(n), lens)
        cols = np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens)
        mat[rows, cols] = codes
    return mat, lens


def _dp_group(qi, cmT, lens, sub, dele, ins):
    """길이가 비슷한 후보 묶음의 가중 편집 거리. cmT: (Lg, ng) 후보 글자 번호(열 단위로 이어진 배치).
    원본 batch_distance 와 같은 덧셈·비교 순서라 결과가 비트까지 같다(최솟값은 묶는 순서와 무관)."""
    Lg, ng = cmT.shape
    ins_c = ins[cmT]
    prev = np.empty((Lg + 1, ng))
    prev[0] = 0.0
    if Lg:
        np.cumsum(ins_c, axis=0, out=prev[1:])
    tmp = np.empty(ng)
    subs = {}
    for a in qi:
        sc = subs.get(a)
        if sc is None:
            sc = subs[a] = sub[a][cmT]
        X = prev + dele[a]
        cur = np.empty_like(prev)
        cur[0] = X[0]
        if Lg:
            M = np.minimum(X[1:], prev[:-1] + sc)
            for j in range(1, Lg + 1):
                np.add(cur[j - 1], ins_c[j - 1], out=tmp)
                np.minimum(M[j - 1], tmp, out=cur[j])
        prev = cur
    return prev[lens, np.arange(ng)]


def _dist_rows(q, mat, lens_all, rows, costs):
    """mat[rows] 의 각 뼈대와 q 사이의 가중 편집 거리(길이 len(rows) 배열). 원본 batch_distance 와 같은 값."""
    sub, dele, ins = costs
    n = len(rows)
    if n == 0:
        return np.zeros(0)
    lens = lens_all[rows].astype(np.int64)
    qi = [CIDX[ch] for ch in q]
    out = np.empty(n)
    # 길이별로 묶어서(긴 후보가 짧은 후보의 계산을 늘리지 않게) 계산한다
    if n <= 160:
        cuts = ()
    else:
        cuts = _LEN_CUTS
    lo = -1
    groups = []
    for hi in cuts:
        groups.append((lo, hi))
        lo = hi
    groups.append((lo, 1 << 30))
    for lo, hi in groups:
        sel = np.flatnonzero((lens > lo) & (lens <= hi)) if len(groups) > 1 else None
        if sel is not None and sel.size == 0:
            continue
        ln = lens if sel is None else lens[sel]
        Lg = int(ln.max())
        rr = rows if sel is None else rows[sel]
        cmT = np.ascontiguousarray(mat[rr, :Lg].T, dtype=np.intp)
        d = _dp_group(qi, cmT, ln, sub, dele, ins)
        if sel is None:
            out = d
        else:
            out[sel] = d
    return out


_LEN_CUTS = (3, 6, 10)


def batch_distance(q, cand_mat, cand_lens, costs):
    """질문 뼈대 q(문자열)와 후보 n개 사이의 가중 편집 거리(길이 n 배열)"""
    n = cand_mat.shape[0]
    return _dist_rows(q, cand_mat, np.asarray(cand_lens), np.arange(n), costs)


# ================================================================ 영어(철자) 쪽
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
LIDX = {c: i for i, c in enumerate(LETTERS)}
_DEL_NON_ALNUM = {c: None for c in range(128) if not (48 <= c <= 57 or 65 <= c <= 90)}


def norm_en(s):
    """대문자로 바꾸고 알파벳·숫자만 남김(악센트 제거). ASCII 글은 NFKD 가 그대로라 바로 처리한다."""
    s = str(s)
    if s.isascii():
        return s.upper().translate(_DEL_NON_ALNUM)
    s = unicodedata.normalize("NFKD", s).upper()
    return "".join(ch for ch in s if ch in LIDX)


def osa_distance(a, b):
    """글자 지우기·넣기·바꾸기와 이웃한 두 글자 맞바꾸기를 각각 1번으로 센 거리"""
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev2 = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ai = a[i - 1]
        for j in range(1, lb + 1):
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ai == b[j - 1] else 1))
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == b[j - 1]:
                v = min(v, prev2[j - 2] + 1)
            cur[j] = v
        prev2, prev = prev, cur
    return prev[lb]


def _peq(q):
    """질문 글자별로 그 글자가 있는 자리를 비트로 표시한 표"""
    peq = {}
    for i, ch in enumerate(q):
        peq[ch] = peq.get(ch, 0) | (1 << i)
    return peq


def osa_bits(peq, m, text):
    """osa_distance(q, text) 와 같은 값. 비트 병렬 방식(Hyyrö 2003, 이웃 글자 맞바꾸기 포함).
    peq=_peq(q), m=len(q) (1 이상). 파이썬 정수는 길이 제한이 없어 q 길이 제한이 없다."""
    mask = 1 << (m - 1)
    vp = (1 << m) - 1
    vn = 0
    d0 = 0
    pm_old = 0
    dist = m
    get = peq.get
    for ch in text:
        pm = get(ch, 0)
        tr = (((~d0) & pm) << 1) & pm_old
        d0 = (((pm & vp) + vp) ^ vp) | pm | vn | tr
        hp = vn | ~(d0 | vp)
        hn = d0 & vp
        if hp & mask:
            dist += 1
        if hn & mask:
            dist -= 1
        hp = (hp << 1) | 1
        hn = hn << 1
        vp = hn | ~(d0 | hp)
        vn = hp & d0
        pm_old = pm
    return dist


def pos(v):
    """양수 숫자면 float, 아니면 None"""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if (x == x and x > 0 and x != float("inf")) else None


# ================================================================ 목록(카탈로그)
_NORM_LUT = np.full(256, 255, dtype=np.uint8)  # 바이트 -> 글자 번호(A-Z=0~25, 0-9=26~35)
for _i, _c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"):
    _NORM_LUT[ord(_c)] = _i


class Catalog:
    """공식 선박 목록을 한 번 읽어 두고, 한글·영어 이름 비교에 필요한 배열을 만들어 둔다.
    소리 뼈대(한글 줄에서만 쓰임)는 처음 필요할 때 후보별로 만들어 채워 둔다(ensure_keys / ensure_cv)."""

    def __init__(self, ids, names, gts, types=None, flags=None):
        n = len(ids)
        self.n = n
        self.ids = [str(x) for x in ids]
        self.names = ["" if x is None else str(x) for x in names]
        gt = np.zeros(n, dtype=np.float64)
        for i, v in enumerate(gts):
            p = pos(v)
            if p is not None:
                gt[i] = p
        self.gt = gt
        valid = gt > 0
        self.order = np.flatnonzero(valid)[np.argsort(gt[valid], kind="mergesort")]
        self.sorted_gt = gt[self.order]
        self.id2i = {v: i for i, v in enumerate(self.ids)}
        # 목록의 영어 선종·국적(같은 줄의 한글 선종·국적과의 '어울림' 계산에 쓴다)
        self.types = ["" if x is None else str(x) for x in (types if types is not None else [""] * n)]
        self.flags = ["" if x is None else str(x) for x in (flags if flags is not None else [""] * n)]
        tu, fu = sorted(set(self.types)), sorted(set(self.flags))
        self.type_ix = {t: i for i, t in enumerate(tu)}
        self.flag_ix = {t: i for i, t in enumerate(fu)}
        self.nt, self.nf = len(tu), len(fu)
        self.tid = np.fromiter(map(self.type_ix.__getitem__, self.types), dtype=np.int64, count=n)
        self.fid = np.fromiter(map(self.flag_ix.__getitem__, self.flags), dtype=np.int64, count=n)

        # 정규화한 이름과 글자 수 표
        self.nnames = [norm_en(nm) for nm in self.names]
        self.nlen = np.fromiter(map(len, self.nnames), dtype=np.int32, count=n)
        tot = int(self.nlen.sum())
        if tot:
            codes = _NORM_LUT[np.frombuffer("".join(self.nnames).encode("ascii"), dtype=np.uint8)].astype(np.int64)
            rows = np.repeat(np.arange(n, dtype=np.int64), self.nlen)
            cntT = np.bincount(codes * n + rows, minlength=36 * n).reshape(36, n).astype(np.uint8)
        else:
            cntT = np.zeros((36, n), dtype=np.uint8)
        self.cntT = cntT  # (36, n) 목록 순서. 글자별로 이어진 배치
        self.cntT_sorted = np.ascontiguousarray(cntT[:, self.order])  # (36, 유효수) 총톤수 순서
        self.nlen_sorted = self.nlen[self.order]
        self._cnt = None
        self.name_index = {}
        idx = self.name_index
        for r, x in enumerate(self.nnames):
            if x:
                lst = idx.get(x)
                if lst is None:
                    idx[x] = [r]
                else:
                    lst.append(r)

        # 이름 속 숫자(문자열로 묶어 같은지만 비교하므로 번호는 아무렇게나 매겨도 된다)
        has_dig = cntT[26:36].any(axis=0)
        for r, nm in enumerate(self.names):  # ASCII 가 아닌 이름은 숫자 모양이 다양할 수 있어 모두 따로 본다
            if not nm.isascii():
                has_dig[r] = True
        self.dstr_id = {"": 0}
        dig_ids = np.zeros(n, dtype=np.int64)
        for r in np.flatnonzero(has_dig).tolist():
            ds = _name_digits(self.names[r])
            if ds:
                dig_ids[r] = self.dstr_id.setdefault("|".join(ds), len(self.dstr_id))
        self.dig_ids = dig_ids
        self.empty_id = 0

        self._tri = {}
        self.costs = default_costs()
        self.kdone = None  # 소리 뼈대 표는 처음 필요할 때 만든다

    @property
    def cnt(self):
        """(n, 36) 글자 수 행렬(원본과 같은 모양). 새 코드는 cntT 를 쓴다."""
        if self._cnt is None:
            self._cnt = np.ascontiguousarray(self.cntT.T)
        return self._cnt

    # ---- 소리 뼈대: 필요한 후보만, 처음 필요할 때 만든다
    def _alloc_keys(self):
        n = self.n
        self.kdone = np.zeros(n, dtype=bool)
        self.cdone = np.zeros(n, dtype=bool)
        self.cstr1 = [None] * n
        self.cstr2 = [None] * n
        self.mat1 = np.full((n, 40), PAD, dtype=np.int8)
        self.len1 = np.zeros(n, dtype=np.int32)
        self.mat2 = np.full((n, 40), PAD, dtype=np.int8)
        self.len2 = np.zeros(n, dtype=np.int32)
        self.cmat1 = np.full((n, 64), PAD, dtype=np.int8)
        self.clen1 = np.zeros(n, dtype=np.int32)
        self.cmat2 = np.full((n, 64), PAD, dtype=np.int8)
        self.clen2 = np.zeros(n, dtype=np.int32)
        self.has2 = np.zeros(n, dtype=bool)
        self.first1 = np.full(n, -1, dtype=np.int64)
        self.last1 = np.full(n, -1, dtype=np.int64)
        self.syl_en = np.zeros(n, dtype=np.int64)
        self.nw_en = np.zeros(n, dtype=np.int64)

    def ensure_keys(self, idx):
        """후보 번호 배열 idx 의 자음 뼈대(mat1/len1/mat2/len2/has2/first1/last1)와 음절·낱말 수를 채운다."""
        if self.kdone is None:
            self._alloc_keys()
        todo = idx[~self.kdone[idx]]
        if todo.size == 0:
            return
        names = self.names
        ks1, ks2, syl, nw = [], [], [], []
        c1, c2 = self.cstr1, self.cstr2
        for i in todo.tolist():
            a, b, ca, cb, sy, nwd = _name_info(names[i])
            ks1.append(a)
            ks2.append(b)
            c1[i] = ca
            c2[i] = cb
            syl.append(sy)
            nw.append(nwd)
        m1, l1 = encode(ks1)
        m2, l2 = encode(ks2)
        self.mat1[todo] = m1
        self.len1[todo] = l1
        self.mat2[todo] = m2
        self.len2[todo] = l2
        self.has2[todo] = np.fromiter(map(str.__ne__, ks1, ks2), dtype=bool, count=len(ks1))
        self.first1[todo] = [CIDX[k[0]] if k else -1 for k in ks1]
        self.last1[todo] = [CIDX[k[-1]] if k else -1 for k in ks1]
        self.syl_en[todo] = syl
        self.nw_en[todo] = nw
        self.kdone[todo] = True

    def ensure_cv(self, idx):
        """후보 번호 배열 idx 의 모음 포함 뼈대(cmat1/clen1/cmat2/clen2)를 채운다."""
        self.ensure_keys(idx)
        todo = idx[~self.cdone[idx]]
        if todo.size == 0:
            return
        lst = todo.tolist()
        m1, l1 = encode([self.cstr1[i] for i in lst], 64)
        m2, l2 = encode([self.cstr2[i] for i in lst], 64)
        self.cmat1[todo] = m1
        self.clen1[todo] = l1
        self.cmat2[todo] = m2
        self.clen2[todo] = l2
        self.cdone[todo] = True

    def ensure_all_keys(self):
        self.ensure_keys(np.arange(self.n))

    def trigrams(self, i):
        t = self._tri.get(i)
        if t is None:
            t = _grams(self.nnames[i], 3)
            self._tri[i] = t
        return t


def _grams(s, width):
    if len(s) < width:
        return frozenset((s,)) if s else frozenset()
    return frozenset(s[i:i + width] for i in range(len(s) - width + 1))


def _rank(values):
    r = np.empty(len(values))
    r[np.argsort(values, kind="stable")] = np.arange(len(values))
    return r


# ================================================================ 한글 이름 줄: 후보와 특징
H_FEATS = ["d", "dn", "d_gap", "d_rank_log", "d_zero", "qlen", "clen", "len_diff", "first_match", "last_match",
           "syl_ko", "syl_en", "syl_diff", "nw_ko", "nw_en", "nw_diff", "dig_eq", "dig_q", "dig_c", "dig_extra",
           "dig_missing", "dig_conflict", "rel_i", "rel_d", "rel", "exact", "rel_gap", "rel_rank_log", "rel_excess",
           "log_gt", "n_exact", "n_win_log", "n_dzero", "s1", "d_cv", "dn_cv", "d_cv_gap", "d_cv_rank_log"]


def _two_key_distance(q, cat, rows, mat1, len1, mat2, len2, has2):
    """rows 후보들과 질문 뼈대 q 의 거리: 첫째 읽기, 둘째 읽기(있는 후보만)의 작은 쪽"""
    d = _dist_rows(q, mat1, len1, rows, cat.costs)
    m2 = has2[rows]
    if m2.any():
        d[m2] = np.minimum(d[m2], _dist_rows(q, mat2, len2, rows[m2], cat.costs))
    return d


def _ref_rank(v, nref):
    """앞 nref 개(기준 후보)만으로 매긴 순위. 기준 후보는 _rank(v[:nref]) 와 같고, 더한 후보는 '기준 후보 뒤에 붙였을 때'의 순위."""
    if nref >= len(v):
        return _rank(v)
    r = np.empty(len(v))
    r[:nref] = _rank(v[:nref])
    r[nref:] = np.searchsorted(np.sort(v[:nref], kind="stable"), v[nref:], "right")
    return r


def hangul_features(cat, name, g, ig, K=100, window=0.10, extra_fn=None):
    """한글 이름 줄 하나 → (후보 번호 배열, 특징 행렬). 총톤수가 둘 다 없으면 None.
    v4a: extra_fn(cands, s1, top) 이 cands 안의 위치 배열을 돌려주면 그 배들을 후보 뒤에 더한다(앞 len(top) 개 = v3j 후보와 특징이 똑같음)."""
    vals = [v for v in (g, ig) if v is not None]
    if not vals:
        return None
    qi = hangul_info(name)
    q = qi["key"][:40]  # 실제 이름은 최대 10 정도라 영향 없음. 비정상적으로 긴 이름이 계산을 늘리지 않게 하는 상한
    qdstr = "|".join(qi["digits"])
    lo, hi = min(vals) / (1.0 + window), max(vals) / (1.0 - window)
    a = int(np.searchsorted(cat.sorted_gt, lo, "left"))
    b = int(np.searchsorted(cat.sorted_gt, hi, "right"))
    cands = cat.order[a:b]
    n = len(cands)
    if n == 0:
        return None
    cat.ensure_keys(cands)
    d = _two_key_distance(q, cat, cands, cat.mat1, cat.len1, cat.mat2, cat.len2, cat.has2)
    cg = cat.gt[cands]
    rel_i = np.abs(ig - cg) / cg if ig else np.full(n, 2.0)
    rel_d = np.abs(g - cg) / cg if g else np.full(n, 2.0)
    rel = np.minimum(rel_i, rel_d)
    exact = np.zeros(n, dtype=bool)
    for v in vals:
        exact |= (cg == v)
    qid = cat.dstr_id.get(qdstr, -1)
    dig_eq = cat.dig_ids[cands] == qid
    dig_q = float(bool(qdstr))
    dig_c = (cat.dig_ids[cands] != cat.empty_id).astype(float)
    qlen = len(q)
    dn = d / (qlen + 1.0)
    s1 = dn + 2 * rel - 0.2 * exact + 0.15 * (~dig_eq)
    top = np.argsort(s1, kind="stable")[:K]
    nref = len(top)
    if extra_fn is not None:
        mask = np.zeros(n, dtype=bool)
        mask[top] = True
        ex = extra_fn(cands, s1, mask)
        if len(ex):
            top = np.concatenate([top, ex])
    d_rank = _rank(d)
    rel_rank = _rank(rel)
    dmin, rmin = d.min(), rel.min()
    n_exact, n_dzero = float(exact.sum()), float((d < 1e-9).sum())
    ci = cands[top]
    qcv = qi["cv"][:64]
    cat.ensure_cv(ci)
    dcv = _two_key_distance(qcv, cat, ci, cat.cmat1, cat.clen1, cat.cmat2, cat.clen2, cat.has2)
    dcv_rank = _ref_rank(dcv, nref)
    t = len(top)
    X = np.column_stack([
        d[top], dn[top], d[top] - dmin, np.log1p(d_rank[top]), (d[top] < 1e-9).astype(float),
        np.full(t, qlen), cat.len1[ci], cat.len1[ci] - qlen,
        (cat.first1[ci] == (CIDX[q[0]] if q else -2)).astype(float), (cat.last1[ci] == (CIDX[q[-1]] if q else -2)).astype(float),
        np.full(t, qi["syl"]), cat.syl_en[ci], qi["syl"] - cat.syl_en[ci],
        np.full(t, qi["nwords"]), cat.nw_en[ci], qi["nwords"] - cat.nw_en[ci],
        dig_eq[top].astype(float), np.full(t, dig_q), dig_c[top],
        ((dig_c[top] > 0) & (dig_q == 0)).astype(float), ((dig_c[top] == 0) & (dig_q > 0)).astype(float),
        ((dig_c[top] > 0) & (dig_q > 0) & (~dig_eq[top])).astype(float),
        rel_i[top], rel_d[top], rel[top], exact[top].astype(float), rel[top] - rmin, np.log1p(rel_rank[top]),
        np.maximum(0.0, rel[top] - 0.052), np.log(cg[top]), np.full(t, n_exact), np.full(t, np.log(n)),
        np.full(t, n_dzero), s1[top],
        dcv, dcv / (len(qcv) + 1.0), dcv - dcv[:nref].min(), np.log1p(dcv_rank),
    ]).astype(np.float32)
    return ci, X


# ================================================================ 한글 이름 줄인데 총톤수가 둘 다 없을 때: 이름 후보 안에서 다시 고르기 (v3i)
NOGT_K = 200  # 후보 수. 목록 전체에서 소리 뼈대 거리(+숫자 벌점)로 뽑는다(train 한글 줄의 정답이 들어 있는 비율 99.9%)
NOGT_PEN_DIG = 0.15  # 숫자가 다른 후보에 주는 1차 점수 벌점 (기존 비상 방법과 같은 값)
NOGT_FEATS = ["d", "dn", "d_gap", "d_rank_log", "d_zero", "clen", "len_diff", "first_match", "last_match", "syl_diff", "nw_diff",
              "dig_eq", "dig_c", "dig_extra", "dig_missing", "dig_conflict", "d_cv", "d_cv_gap", "d_cv_rank_log"]


def nogt_layout():
    """hangul_nogt 블록의 특징 이름 배치: 이름 특징 19 + 끝 숫자 4 + 선종·국적·연도 6 = 29"""
    return NOGT_FEATS + tailnum.TAIL_FEATS[:4] + EXTRA_FEATS


def hangul_nogt_features(cat, name, ct, K=NOGT_K):
    """한글 이름 줄 하나 → (후보 번호 배열, 이름 특징 행렬 (K x 23)). 총톤수는 쓰지 않는다. 그 줄의 이름과 목록만 쓴다.
    ct: tailnum.CatalogTails (목록의 끝 숫자 표). 뒤에 Tables.features(...) 6열을 붙여 점수를 낸다."""
    cat.ensure_all_keys()  # 목록 전체와 비교하므로 소리 뼈대가 모두 필요(처음 한 번만 만든다)
    qi = hangul_info(name)
    q = qi["key"][:40]
    qlen = len(q)
    d = _two_key_distance(q, cat, np.arange(cat.n), cat.mat1, cat.len1, cat.mat2, cat.len2, cat.has2)
    qid = cat.dstr_id.get("|".join(qi["digits"]), -1)
    dig_eq = cat.dig_ids == qid
    s1 = d / (qlen + 1.0) + NOGT_PEN_DIG * (~dig_eq)
    ci = np.argsort(s1, kind="stable")[:K]
    d_rank = _rank(d)
    dmin = d.min()
    qcv = qi["cv"][:64]
    cat.ensure_cv(ci)
    dcv = _two_key_distance(qcv, cat, ci, cat.cmat1, cat.clen1, cat.cmat2, cat.clen2, cat.has2)
    dig_q = float(bool(qi["digits"]))
    dig_c = (cat.dig_ids[ci] != cat.empty_id).astype(float)
    t = len(ci)
    X = np.column_stack([
        d[ci], d[ci] / (qlen + 1.0), d[ci] - dmin, np.log1p(d_rank[ci]), (d[ci] < 1e-9).astype(float),
        cat.len1[ci], cat.len1[ci] - qlen,
        (cat.first1[ci] == (CIDX[q[0]] if q else -2)).astype(float), (cat.last1[ci] == (CIDX[q[-1]] if q else -2)).astype(float),
        qi["syl"] - cat.syl_en[ci], qi["nwords"] - cat.nw_en[ci],
        dig_eq[ci].astype(float), dig_c, ((dig_c > 0) & (dig_q == 0)).astype(float), ((dig_c == 0) & (dig_q > 0)).astype(float),
        ((dig_c > 0) & (dig_q > 0) & (~dig_eq[ci])).astype(float),
        dcv, dcv - dcv.min(), np.log1p(_rank(dcv)),
    ]).astype(np.float32)
    tailc = tailnum.tail_columns(ct, ci, tailnum.query_info(name))[:, :4].astype(np.float32)
    return ci, np.hstack([X, tailc])


# ================================================================ 영어(그 밖) 이름 줄: 후보와 특징
E_FEATS = ["osa", "osa_norm", "is_exact", "len_q", "len_c", "len_diff", "prefix_ratio", "suffix_ratio", "tri_jacc",
           "dig_eq", "dig_conflict", "dig_extra", "dig_missing", "rel_i", "rel_d", "rel", "gt_exact", "rel_excess",
           "gt_missing", "log_gt", "osa_gap", "n_exact", "n_close", "osa_rank_log", "rel_gap", "L1", "s1",
           "pool_log"]


def _l1_from_counts(cntT, sl, nlen_part, qlen, qpairs):
    """글자 수 차이의 합 L1 = 이름 길이 + 질문 길이 - 2 * sum(min(후보 글자수, 질문 글자수)). 정수라 원본과 정확히 같다.
    sl: 글자 수 표(36, n)에서 쓸 열 범위(slice) 또는 번호 배열."""
    acc = np.zeros(len(nlen_part), dtype=np.int16)
    for k, c in qpairs:
        acc += np.minimum(cntT[k, sl], c)
    return nlen_part + qlen - 2 * acc


def english_features(cat, name, g, ig, K=60, window=0.10, extra_fn=None):
    """영어 등 이름 줄 하나 → (후보 번호 배열, 특징 행렬)
    v4a: extra_fn(pool, vals) 가 목록 번호 배열을 돌려주면 후보 뒤에 더한다. 후보 안 상대값(최소·개수·순위)은 앞의 v3j 후보만으로 계산 → v3j 후보의 특징은 똑같다."""
    qn = norm_en(name)[:64]  # 목록 이름은 최대 35글자라 영향 없음(비정상적으로 긴 이름 대비 상한)
    qlen = len(qn)
    qc = {}
    for ch in qn:
        qc[ch] = qc.get(ch, 0) + 1
    qpairs = [(LIDX[ch], c) for ch, c in qc.items()]
    vals = [v for v in (g, ig) if v is not None]
    has_gt = bool(vals)
    a = b = 0
    if has_gt:
        lo, hi = min(vals) / (1.0 + window), max(vals) / (1.0 - window)
        a = int(np.searchsorted(cat.sorted_gt, lo, "left"))
        b = int(np.searchsorted(cat.sorted_gt, hi, "right"))
        if b - a == 0:
            has_gt = False
    if has_gt:
        win = cat.order[a:b]  # 총톤수 순서의 연속 구간
        sl = slice(a, b)
        L1 = _l1_from_counts(cat.cntT_sorted, sl, cat.nlen_sorted[sl], qlen, qpairs)
        dl = np.abs(cat.nlen_sorted[sl] - qlen)
        cg_w = cat.sorted_gt[sl]
        rel_w = np.full(len(win), 2.0)
        for v in vals:
            rel_w = np.minimum(rel_w, np.abs(v - cg_w) / np.maximum(cg_w, 1.0))
        s1_w = L1 + 0.5 * dl + 20.0 * np.minimum(rel_w, 2.0)
    else:
        win = np.arange(cat.n)
        L1 = _l1_from_counts(cat.cntT, slice(None), cat.nlen, qlen, qpairs)
        dl = np.abs(cat.nlen - qlen)
        s1_w = (L1 + 0.5 * dl).astype(np.float64)
    k = min(K, len(win))
    top = np.argpartition(s1_w, k - 1)[:k] if len(win) > k else np.arange(len(win))
    pool = win[top]
    exact_idx = cat.name_index.get(qn)
    if exact_idx:
        pool = np.unique(np.concatenate([pool, np.array(exact_idx, dtype=pool.dtype)]))
    else:
        pool = np.sort(pool)
    nref = len(pool)
    if extra_fn is not None:
        ex = extra_fn(pool, vals)
        if len(ex):
            pool = np.concatenate([pool, np.asarray(ex, dtype=pool.dtype)])
    m = len(pool)
    qtri = _grams(qn, 3)
    nq = len(qtri)
    nn = cat.nnames
    osa_l, plen_l, slen_l, tri_l = [], [], [], []
    peq = _peq(qn) if qlen else None
    for c in pool.tolist():
        cname = nn[c]
        lc = len(cname)
        if qlen == 0:
            osa_l.append(lc)
        else:
            osa_l.append(osa_bits(peq, qlen, cname))
        mx = max(qlen, lc, 1)
        p = 0
        for x, y in zip(qn, cname):
            if x != y:
                break
            p += 1
        s = 0
        for x, y in zip(reversed(qn), reversed(cname)):
            if x != y:
                break
            s += 1
        plen_l.append(p / mx)
        slen_l.append(s / mx)
        ct = cat.trigrams(c)
        if nq and ct:
            inter = len(qtri & ct)
            tri_l.append(inter / (nq + len(ct) - inter))
        else:
            tri_l.append(0.0)
    osa = np.array(osa_l, dtype=np.float64)
    plen = np.array(plen_l, dtype=np.float64)
    slen = np.array(slen_l, dtype=np.float64)
    tri = np.array(tri_l, dtype=np.float64)
    clen = cat.nlen[pool].astype(float)
    mxl = np.maximum(np.maximum(clen, qlen), 1.0)
    cg = cat.gt[pool]
    if has_gt:
        rel_i = np.abs(ig - cg) / np.maximum(cg, 1.0) if ig else np.full(m, 2.0)
        rel_d = np.abs(g - cg) / np.maximum(cg, 1.0) if g else np.full(m, 2.0)
        rel = np.minimum(rel_i, rel_d)
        rel = np.where(cg > 0, rel, 2.0)
        gt_exact = np.zeros(m, dtype=bool)
        for v in vals:
            gt_exact |= (cg == v)
    else:
        rel_i = rel_d = rel = np.full(m, 2.0)
        gt_exact = np.zeros(m, dtype=bool)
    qdig = "|".join(_DIG_RE.findall(str(name)))
    qid = cat.dstr_id.get(qdig, -1)
    dig_eq = cat.dig_ids[pool] == qid
    dig_c = (cat.dig_ids[pool] != cat.empty_id)
    dig_q = bool(qdig)
    # 1차 점수(풀 안에서 다시 계산)
    L1p = _l1_from_counts(cat.cntT, pool, cat.nlen[pool], qlen, qpairs)
    s1p = L1p + 0.5 * np.abs(cat.nlen[pool] - qlen) + (20.0 * np.minimum(rel, 2.0) if has_gt else 0.0)
    X = np.column_stack([
        osa, osa / mxl, (osa == 0).astype(float), np.full(m, qlen), clen, clen - qlen, plen, slen, tri,
        dig_eq.astype(float), (dig_c & dig_q & ~dig_eq).astype(float), (dig_c & (not dig_q)).astype(float),
        ((~dig_c) & dig_q).astype(float),
        rel_i, rel_d, rel, gt_exact.astype(float), np.maximum(0.0, rel - 0.052) if has_gt else np.zeros(m),
        np.full(m, 0.0 if has_gt else 1.0), np.log(np.maximum(cg, 1.0)),
        osa - osa[:nref].min(), np.full(m, float((osa[:nref] == 0).sum())), np.full(m, float((osa[:nref] <= 2).sum())),
        np.log1p(_ref_rank(osa, nref)), rel - rel[:nref].min(), L1p, s1p, np.full(m, np.log(nref)),
    ]).astype(np.float32)
    return pool, X


# ================================================================ 같은 줄의 한글 선종·국적·입항 연도 → 목록 후보와의 '어울림'
EXTRA_FEATS = ["type_lp", "type_gap", "flag_lp", "flag_gap", "flag_missing", "year_norm"]
# v4c-영어학습2: 영어 학습 고르기의 특징 배치 = v4c 영어 특징 34개 + 낱말 특징 14개(wordx) + 더한 후보 표시·출처·같은 이름 배 수·목록 톤수 빈 배 5개
EN2_FEATS = E_FEATS + EXTRA_FEATS + wordx.EN_WFEATS + ["is_extra", "src_glob", "src_tok", "log_dup", "cand_gt_missing"]
# v4c-영어학습3: v2 특징 53개 + 약칭 후보 표시·후보 안 톤수 가까운 순위·가장 가까움·첫 낱말 같음 4개
EN3_FEATS = EN2_FEATS + ["src_abbr", "ton_rank", "ton_closest", "first_tok_eq"]
# v4c-영어학습6: v3 특징 57개 + 개명 구제를 '최종 답' 대신 후보·특징으로(구제가 고른 배 표시, 그 줄에서 구제가 작동했는지)
EN6_FEATS = EN3_FEATS + ["is_rescue", "rescue_fired"]


def parse_year(v):
    try:
        y = int(float(v))
    except (TypeError, ValueError, OverflowError):  # v3j: 'inf' 같은 값(OverflowError)도 연도 없음으로 본다
        return None
    return y if 1900 < y < 2100 else None


def year_bucket(y):
    if y is None:
        return None
    return 0 if y <= 2018 else (1 if y <= 2021 else (2 if y <= 2023 else 3))


class Tables:
    """train 에서 센 '한글 선종·국적 ↔ 목록 영어 선종·국적' 짝 횟수로 어울림(로그 확률)을 계산한다. 그 줄 자신의 값만 쓴다.
    spec = {"alpha":0.5, "type_counts":{한글선종:{영어선종:횟수}}, "flag_counts":{한글국적:{"0~3(입항연도 구간)":{영어국적:횟수}}}}"""

    def __init__(self, spec, cat, alpha=None):
        spec = spec or {}
        self.cat = cat
        self.alpha = float(spec.get("alpha", 0.5)) if alpha is None else alpha
        self.type_counts = spec.get("type_counts", {})
        self.flag_counts = spec.get("flag_counts", {})
        self._t = {}
        self._f = {}

    def _type_vec(self, ko_type):
        v = self._t.get(ko_type)
        if v is None:
            c = np.zeros(self.cat.nt)
            for en, cnt in self.type_counts.get(ko_type, {}).items():
                j = self.cat.type_ix.get(en)
                if j is not None:
                    c[j] += cnt
            v = np.log((c + self.alpha) / (c.sum() + self.alpha * self.cat.nt))
            self._t[ko_type] = v
        return v

    def _flag_vec(self, ko_flag, yb):
        key = (ko_flag, yb)
        v = self._f.get(key)
        if v is None:
            c = np.zeros(self.cat.nf)
            d = self.flag_counts.get(ko_flag, {})
            for b in ([str(yb)] if yb is not None else list(d.keys())):
                for en, cnt in d.get(b, {}).items():
                    j = self.cat.flag_ix.get(en)
                    if j is not None:
                        c[j] += cnt
            v = np.log((c + self.alpha) / (c.sum() + self.alpha * self.cat.nf))
            self._f[key] = v
        return v

    def features(self, ci, ko_type, ko_flag, year, nref=None):
        """후보 번호 배열 ci → (len(ci) x 6) 특징. 값이 없으면 0(그 줄 안의 순위에는 영향 없음).
        v4a: nref 가 있으면 '최댓값과의 차이'를 앞 nref 개(v3j 후보)의 최댓값 기준으로 잰다."""
        n = len(ci)
        if nref is not None and nref < n:
            X = self.features(ci, ko_type, ko_flag, year)
            if nref > 0:
                X[:, 1] = X[:, 0] - X[:nref, 0].max()
                X[:, 3] = X[:, 2] - X[:nref, 2].max()
            return X
        tl = self._type_vec(ko_type)[self.cat.tid[ci]] if ko_type else np.zeros(n)
        if ko_flag:
            fl = self._flag_vec(ko_flag, year_bucket(year))[self.cat.fid[ci]]
            miss = 0.0
        else:
            fl = np.zeros(n)
            miss = 1.0
        yr = (year - 2015) / 11.0 if year is not None else 0.5
        return np.column_stack([tl, tl - tl.max(), fl, fl - fl.max(), np.full(n, miss), np.full(n, yr)]).astype(np.float32)


# ================================================================ 점수 계산 · 예측
def linear_score(p, X):
    mean = np.asarray(p["mean"], dtype=np.float64)
    scale = np.asarray(p["scale"], dtype=np.float64)
    coef = np.asarray(p["coef"], dtype=np.float64)
    if X.shape[1] != coef.shape[0]:
        raise ValueError("feature count %d != parameter count %d" % (X.shape[1], coef.shape[0]))
    return ((X.astype(np.float64) - mean) / scale) @ coef + float(p.get("intercept", 0.0))


def load_params(path):
    with open(path, "r", encoding="utf-8") as f:
        p = json.load(f)
    # v4c-영어학습: 같은 폴더에 en_rank.json(설정)이 있으면 "en_rank" 블록으로 읽고, 모델 파일 경로를 이 폴더 기준으로 바꾼다.
    # 없으면 v4c 와 똑같다.
    here = os.path.dirname(os.path.abspath(path))
    er = os.path.join(here, "en_rank.json")
    if "en_rank" not in p and os.path.isfile(er):
        with open(er, "r", encoding="utf-8") as f:
            p["en_rank"] = json.load(f)
        # v4c-영어학습5: "model_files"(여러 모델, 점수 평균)가 있으면 그 목록을, 없으면 "model_file" 하나를 쓴다
        files = p["en_rank"].get("model_files") or [p["en_rank"]["model_file"]]
        p["en_rank"]["model_paths"] = [os.path.join(here, x) for x in files]
    # 제출34(사장님 쪽): 같은 폴더에 kr2.json 이 있으면 "hangul_kr2" 블록(한글 순위 가중치 다시 학습한 판)으로 읽는다. 없으면 '한글 A + 영어 v6' 판과 같다.
    k2 = os.path.join(here, "kr2.json")
    if "hangul_kr2" not in p and os.path.isfile(k2):
        with open(k2, "r", encoding="utf-8") as f:
            p["hangul_kr2"] = json.load(f)
    return p


# ================================================================ v4a: 2차 점수(낱말) 특징 배치
STAGE_HEAD = ["s", "s_gap", "is_extra"]
KO_RAW = ["dn", "rel", "exact", "ch_gap_n", "dn_cv"]
EN_RAW = ["osa_norm", "rel", "gt_exact", "tri_jacc", "prefix_ratio", "suffix_ratio"]


def ko_layout():
    return STAGE_HEAD + KO_RAW + wordx.KO_WFEATS


def en_layout():
    return STAGE_HEAD + EN_RAW + wordx.EN_WFEATS


class Matcher:
    def __init__(self, cat, params):
        self.cat = cat
        self.p = params
        self.tables = Tables(params.get("tables"), cat)
        # 호출부호 조회표(train.csv 에서 만든 것). params["memory_enabled"]=False 로 끌 수 있다.
        self.memory = params.get("memory") if params.get("memory_enabled", True) else None
        self.mem_gate = float(params.get("memory_gate", 0.12))
        # v3a: 끝 숫자 특징은 한글 블록에 "tail": true 가 있을 때만 켠다. 켜면 목록 전체의 끝 숫자 배열을 한 번만 만든다(약 0.1초, 줄과 무관).
        # 모수의 특징 이름·개수는 코드가 만드는 특징 배치와 정확히 같아야 한다. 어긋나면 줄마다 조용히 실패하지 않고 여기서 멈춘다
        # (한글 줄은 전체 줄의 일부라서 '절반 넘게 실패하면 멈춤' 장치로는 잡히지 않기 때문).
        hp = params.get("hangul", {})
        self.ct = None
        expect_h = H_FEATS + EXTRA_FEATS
        if hp.get("tail"):
            expect_h = expect_h + tailnum.TAIL_FEATS[:4]
            self.ct = tailnum.CatalogTails.from_catalog(cat)
        # v3c: 한글 소리 학습 특징 5열은 한글 블록에 "chan": true 가 있을 때만 켠다(tail 이 켜져 있어야 함). 목록 전체의 이름을 한 번만 인코딩한다(약 1~2초, 줄과 무관).
        self.chan = None
        self.chan_enc = None
        self.ch_cols = None
        if hp.get("chan"):
            if not hp.get("tail"):
                raise ValueError("chan requires tail")
            self.ch_cols = [int(c) for c in hp["ch_cols"]]
            if any(c < 0 or c >= chan.NCH for c in self.ch_cols) or len(set(self.ch_cols)) != len(self.ch_cols):
                raise ValueError("bad ch_cols")
            expect_h = expect_h + [chan.CH_FEATS[c] for c in self.ch_cols]
            self.chan = chan.Chan.from_json(params["chan"])
            self.chan_enc = chan.LazyEncoded(cat.names)  # v3h: encode_names 와 같은 값을 후보로 꺼낼 때 필요한 행만 만든다(약 1초 -> 줄 처리 중 분산)
        for blk, expect in ((hp, expect_h), (params.get("english", {}), E_FEATS + EXTRA_FEATS)):
            if list(blk.get("feats", [])) != expect or any(len(blk.get(k, [])) != len(expect) for k in ("mean", "scale", "coef")):
                raise ValueError("parameter layout does not match the feature layout")
        # v3e: 영어 줄 개명 구제는 모수 파일에 "rescue" 블록이 있을 때만 켠다. 블록의 특징 이름·개수·상수·선종/국적 열이 코드와 어긋나면 여기서 ValueError 로 멈춘다.
        self.rescue = None
        self.rescue_errors = 0  # 구제 안에서 오류가 난 줄 수(시험용; 오류가 나도 그 줄은 기본 방식의 답을 쓴다)
        rb = params.get("rescue")
        if rb is not None:
            if any(c not in EXTRA_FEATS for c in rename_rescue.COMPAT_SRC):
                raise ValueError("parameter layout does not match the feature layout")
            self._rc_cols = [EXTRA_FEATS.index(c) for c in rename_rescue.COMPAT_SRC]
            self._osa_col = E_FEATS.index("osa")
            self.rescue = rename_rescue.Rescue(cat, rb)
        # v3i: 한글 줄의 총톤수가 둘 다 없을 때의 순위 모델은 모수 파일에 "hangul_nogt" 블록이 있을 때만 켠다("enabled": false 로 끌 수 있다).
        # 특징 이름·순서·개수·후보 수·상수·끝 숫자 표(tail)가 코드와 어긋나면 조용히 틀린 답을 내지 않고 여기서 ValueError 로 멈춘다.
        self.nogt = None
        self.nogt_errors = 0  # 이 경로 안에서 오류가 난 줄 수(시험용; 오류가 나도 그 줄은 기존 비상 방법의 답을 쓴다)
        nb = params.get("hangul_nogt")
        if nb is not None:
            expect_n = nogt_layout()
            c = nb.get("consts")
            if (int(nb.get("version", -1)) != 1 or self.ct is None or list(nb.get("feats", [])) != expect_n
                    or any(len(nb.get(k, [])) != len(expect_n) for k in ("mean", "scale", "coef"))
                    or not isinstance(c, dict) or int(nb.get("K", -1)) != NOGT_K or float(c.get("pen_dig", -1.0)) != NOGT_PEN_DIG):
                raise ValueError("parameter layout does not match the feature layout")
            sc, mn, cf = (np.asarray(nb[k], dtype=np.float64) for k in ("scale", "mean", "coef"))  # 글자나 NaN 이 섞이면 조용히 틀린 점수가 나오므로 여기서 멈춘다
            if not (np.isfinite(sc).all() and np.isfinite(mn).all() and np.isfinite(cf).all() and (sc > 0).all()):
                raise ValueError("parameter layout does not match the feature layout")
            if nb.get("enabled", True):
                self.nogt = nb
        # v4a: 낱말 단위 2차 점수. "word_ko"/"word_en" 블록이 있을 때만 켠다. 특징 이름·개수가 코드와 다르면 여기서 멈춘다.
        self.want_trace = False  # 학습 자료를 만들 때만 True (줄마다 마지막 후보·특징을 last_trace 에 남긴다. 답에는 영향 없음)
        self.last_trace = None
        self._ko_cols = [(H_FEATS + EXTRA_FEATS + tailnum.TAIL_FEATS[:4] + [chan.CH_FEATS[c] for c in (self.ch_cols or [])]).index(c)
                         for c in KO_RAW if self.chan is not None] if self.chan is not None else []
        self._en_cols = [(E_FEATS + EXTRA_FEATS).index(c) for c in EN_RAW]
        self.letter_names = {}
        for ch_, lst in chan.LETTER_NAMES.items():
            for h in lst:
                self.letter_names[h] = self.letter_names.get(h, "") + ch_
        self.wt = wordx.WordTables(cat)
        self.word_ko = self._word_block("word_ko", ko_layout())
        self.word_en = self._word_block("word_en", en_layout())
        # v4c-A(제출30, 사장님): train 배 -> 호출부호 집합 표. "train_ships" 블록이 있고 enabled 일 때만 켠다. 모양이 이상하면 여기서 멈춘다.
        # (제출33 패키지의 matcher.py 와 같은 계산. 한글 줄에만 쓴다 — 아래 predict_index)
        self.train_ships = None
        self.ts_hangul_only = True
        self.ts_max_skip = 3
        self.ts_errors = 0   # 시험용: 이 과정에서 오류가 나서 원래 답을 쓴 줄 수
        self.ts_changed = 0  # 시험용: 답이 바뀐 줄 수
        tb = params.get("train_ships")
        if tb is not None and tb.get("enabled", True):
            ids = tb.get("ids")
            if not isinstance(ids, dict) or not all(isinstance(v, list) for v in ids.values()):
                raise ValueError("bad train_ships block")
            self.train_ships = {str(k): frozenset(str(c).strip() for c in v) for k, v in ids.items()}
            self.ts_hangul_only = bool(tb.get("hangul_only", True))
            self.ts_max_skip = max(1, int(tb.get("max_skip", 3)))
        # 제출34(사장님 쪽): 한글 순위 가중치 다시 학습한 판(kr2). "hangul_kr2" 블록이 있고 enabled 일 때만 켠다. 특징 이름·개수·판 번호가
        # 한글 블록(53열)과 어긋나거나 숫자가 이상하면 조용히 끄지 않고 여기서 ValueError 로 멈춘다. 쓰는 곳은 한글·총톤수 있는 줄의 1차 점수 한 곳뿐.
        # (제출34 패키지의 matcher.py 와 같은 계산)
        self.kr2 = None
        self.kr2_errors = 0  # 이 경로 안에서 오류가 난 줄 수(오류가 나면 그 줄은 원래 가중치의 답을 쓴다)
        kb = params.get("hangul_kr2")
        if kb is not None:
            if (not isinstance(kb, dict) or int(kb.get("version", -1)) != 1 or not isinstance(kb.get("enabled", True), bool)
                    or self.chan is None or list(kb.get("feats", [])) != list(hp.get("feats", []))
                    or any(len(kb.get(k, [])) != len(expect_h) for k in ("mean", "scale", "coef"))):
                raise ValueError("kr2 parameter layout does not match the feature layout")
            sc, mn, cf = (np.asarray(kb[k], dtype=np.float64) for k in ("scale", "mean", "coef"))
            if not (np.isfinite(sc).all() and np.isfinite(mn).all() and np.isfinite(cf).all() and (sc > 0).all()):
                raise ValueError("kr2 parameter layout does not match the feature layout")
            gm, gr, ic = kb.get("gate_m"), kb.get("keep_rel"), kb.get("intercept", 0.0)

            def _num(v):
                return isinstance(v, (int, float)) and not isinstance(v, bool) and bool(np.isfinite(float(v)))
            if (not _num(gm) or float(gm) < 0.0 or not _num(gr) or not (0.0 <= float(gr) < 1.0) or not _num(ic)
                    or kb.get("keep_exact") is not True or "rel" not in list(hp.get("feats", []))):
                raise ValueError("kr2 gate settings are missing or wrong")
            if kb.get("enabled", True):
                self.kr2 = kb
                self.kr2_m = float(gm)
                self.kr2_rel = float(gr)
                self.kr2_relcol = list(hp["feats"]).index("rel")
        self._kr2_on = False  # 1차 점수를 kr2 가중치로 매기는 중인지(도전자 계산 때만 True)
        self._ko_last = None  # 마지막 한글 1차 점수 계산의 (후보 번호, 점수, 특징) — 도전자 문의 점수 차·톤수 가까움 계산용
        self._a_changed = False  # A 규칙(train 배 호출부호 표)이 답을 바꿨는지
        self.kr2_changed = 0  # 시험용: kr2 문을 통과해 답이 바뀐 줄 수
        # v4c-영어학습: 영어 줄 고르기를 LightGBM(텍스트 모델)으로 바꾼다. "en_rank" 블록이 있을 때만 켠다(없으면 v4c 와 같다).
        # 모델은 글자로 읽어 넘긴다(model_str) — 경로에 한글이 있어도 열린다. lightgbm 은 평가 서버에 기본 설치돼 있다.
        self.en_rank = None
        self.en_rank_cfg = None
        self.en_ver = 0
        self.en_rank_errors = 0  # 이 경로 안에서 오류가 난 줄 수(시험용; 오류가 나도 그 줄은 v4c 답을 쓴다)
        self._dup = None
        erb = params.get("en_rank")
        if erb is not None:
            ver = int(erb.get("version", -1))
            if ver == 1:
                if erb.get("featset") not in ("A", "B") or int(erb.get("topm", 0)) < 1:
                    raise ValueError("parameter layout does not match the feature layout")
                nfeat = len(E_FEATS + EXTRA_FEATS) + (3 if erb["featset"] == "B" else 0)
            elif ver in (2, 3, 6):  # v4c-영어학습2·3·6: 후보 넓히기(낱말·글자 구성, 3부터 약칭, 6은 개명 구제를 후보로) + 특징 53·57·59개
                if (int(erb.get("topm", 0)) < 1 or int(erb.get("k_tok", -1)) < 0 or int(erb.get("k_glob", -1)) < 0
                        or int(erb.get("k_abbr", 0)) < 0):
                    raise ValueError("parameter layout does not match the feature layout")
                nfeat = len({2: EN2_FEATS, 3: EN3_FEATS, 6: EN6_FEATS}[ver])
            else:
                raise ValueError("parameter layout does not match the feature layout")
            import lightgbm as lgb
            boosters = []
            for pth in erb["model_paths"]:  # v4c-영어학습5: 시드만 다른 모델 여러 개(점수를 평균한다)
                with open(pth, "r", encoding="utf-8") as f:
                    booster = lgb.Booster(model_str=f.read())
                if booster.num_feature() != nfeat:
                    raise ValueError("parameter layout does not match the feature layout")
                boosters.append(booster)
            self.en_rank = boosters[0]
            self.en_rank_list = boosters
            self.en_rank_cfg = erb
            self.en_ver = ver

    def _word_block(self, key, expect):
        b = self.p.get(key)
        if b is None:
            return None
        if (int(b.get("version", -1)) not in (1, 2) or list(b.get("feats", [])) != expect
                or any(len(b.get(k, [])) != len(expect) for k in ("mean", "scale", "coef"))):
            raise ValueError("parameter layout does not match the feature layout")
        sc, mn, cf = (np.asarray(b[k], dtype=np.float64) for k in ("scale", "mean", "coef"))
        if not (np.isfinite(sc).all() and np.isfinite(mn).all() and np.isfinite(cf).all() and (sc > 0).all()):
            raise ValueError("parameter layout does not match the feature layout")
        if key == "word_ko" and self.chan is None:
            raise ValueError("word_ko requires chan")
        return b if b.get("enabled", True) else None

    def _consistent(self, idx, g, ig):
        """조회로 찾은 배의 목록 총톤수가 그 줄의 총톤수와 크게 어긋나지 않는지(어긋나면 조회 결과를 믿지 않는다)"""
        vals = [v for v in (g, ig) if v is not None]
        cg = float(self.cat.gt[idx])
        if not vals or cg <= 0:
            return True
        return any(abs(v - cg) / cg <= self.mem_gate for v in vals)

    def _nearest_gt(self, g, ig):
        vals = [v for v in (g, ig) if v is not None]
        cat = self.cat
        if not vals or len(cat.sorted_gt) == 0:
            return 0
        v = vals[-1]
        pos_ = int(np.searchsorted(cat.sorted_gt, v))
        pos_ = min(max(pos_, 0), len(cat.sorted_gt) - 1)
        return int(cat.order[pos_])

    def _hangul_name_only(self, name):
        """한글 이름 줄인데 총톤수가 둘 다 없을 때의 비상 방법: 목록 전체에서 소리 뼈대 거리가 가장 가까운 배"""
        cat = self.cat
        cat.ensure_all_keys()  # 속도 개선: 소리 뼈대는 필요할 때 만든다(여기서는 목록 전체가 필요)
        qi = hangul_info(name)
        q = qi["key"][:40]
        d = _two_key_distance(q, cat, np.arange(cat.n), cat.mat1, cat.len1, cat.mat2, cat.len2, cat.has2)
        qid = cat.dstr_id.get("|".join(qi["digits"]), -1)
        s = d / (len(q) + 1.0) + 0.15 * (cat.dig_ids != qid)
        return int(np.argmin(s))

    def _hangul_nogt(self, name, ko_type, ko_flag, year, exclude=None):
        """v3i: 한글 이름 줄인데 총톤수가 둘 다 없을 때. 이름 소리 뼈대 거리로 후보 NOGT_K 개를 뽑고, 이름·숫자 특징과 같은 줄의 선종·국적·입항 연도 단서를
        합친 선형 점수로 다시 고른다. 그 줄 자신의 값과 목록, 모수 파일의 숫자만 쓴다. 이 경로 안에서 오류가 나면 기존 비상 방법의 답을 쓴다.
        v4c-A: exclude(목록 번호 집합)가 있으면 그 배들을 빼고 고른다. 뺄 수 없으면 None(부른 쪽이 원래 답을 쓴다)."""
        try:
            ci, X = hangul_nogt_features(self.cat, name, self.ct, K=NOGT_K)
            X = np.hstack([X, self.tables.features(ci, ko_type, ko_flag, year)])
            sc = linear_score(self.nogt, X)
            if exclude:
                sc = np.where(np.isin(ci, np.fromiter(exclude, dtype=np.int64)), -np.inf, sc)
                if not np.isfinite(sc).any():
                    return None
            return int(ci[int(np.argmax(sc))])
        except Exception:
            if exclude:
                raise
            self.nogt_errors += 1
            return self._hangul_name_only(name)

    def predict_index(self, name, g, ig, call_sign=None, ko_type=None, ko_flag=None, year=None):
        """제출34(사장님 쪽)와 같은 계산: 먼저 '한글 A + 영어 v6' 판과 똑같이 답을 낸다(_predict_a, 한글 A 규칙까지 끝냄). kr2 가 켜져 있고
        한글·총톤수 있는 줄이면, 다시 학습한 한글 가중치로 같은 후보를 다시 매겨 '도전자 답'을 내고, 아래를 모두 만족할 때만 도전자 답으로 바꾼다.
        하나라도 아니면 원래 답 그대로.
          ① 원래 경로에서 A 규칙이 답을 바꾸지 않았음(A 규칙이 고친 줄은 손대지 않음)
          ② 원래 답의 목록 총톤수가 그 줄 기록(두 칸 중 하나)과 똑같지 않고, 가까운 칸과의 상대 차(특징 rel)도 keep_rel 이상
          ③ 도전자 경로에서도 A 규칙이 답을 바꾸지 않았음
          ④ kr2 1차 점수에서 '도전자 답 − 원래 답' ≥ gate_m
        도전자 계산에서 어떤 오류가 나도 그 줄은 원래 답을 쓴다(kr2_errors 에 셈). 영어 줄은 어느 표도 쓰지 않으므로 답이 영어학습 v6 와 같다."""
        self._kr2_on = False
        self._ko_last = None
        old = self._predict_a(name, g, ig, call_sign, ko_type, ko_flag, year)
        if self.kr2 is None or self._a_changed or (g is None and ig is None):
            return old
        try:
            nm = unicodedata.normalize("NFC", "" if name is None else str(name))
            if not is_hangul(nm) or self._ko_last is None:
                return old
            cg = float(self.cat.gt[old])
            if any(v is not None and float(v) == cg for v in (g, ig)):
                return old
            ci0, _s0, X0 = self._ko_last
            k0 = np.flatnonzero(ci0 == int(old))
            if len(k0) == 0 or not float(X0[int(k0[0]), self.kr2_relcol]) >= self.kr2_rel:
                return old
            self._ko_last = None
            self._kr2_on = True
            try:
                new = self._predict_a(name, g, ig, call_sign, ko_type, ko_flag, year)
            finally:
                self._kr2_on = False
            if int(new) == int(old) or self._a_changed or self._ko_last is None:
                return old
            ci, sn, _x = self._ko_last
            ko = np.flatnonzero(ci == int(old))
            kn = np.flatnonzero(ci == int(new))
            if len(ko) == 0 or len(kn) == 0:
                return old
            if not float(sn[int(kn[0])] - sn[int(ko[0])]) >= self.kr2_m:
                return old
            self.kr2_changed += 1
            return int(new)
        except Exception:
            self._kr2_on = False
            self.kr2_errors += 1
            return old

    def _predict_a(self, name, g, ig, call_sign=None, ko_type=None, ko_flag=None, year=None):
        """'한글 A + 영어 v6' 판(submit_v4c_한글A_영어6)의 predict_index 와 같은 계산(+ A 규칙이 답을 바꿨는지 _a_changed 에 표시).
        v4c-A(제출30, 사장님): 한글 줄이고 params 의 train_ships 가 켜져 있으면, 고른 배가 train 에 나온 배인데 그 줄의 호출부호가
        train 에서 그 배가 쓴 호출부호와 다르면 그 배를 빼고 같은 경로의 다음 후보를 고른다(최대 max_skip 번).
        쓰는 것은 그 줄 자신의 값과 params 안의 표뿐이다. 이 과정에서 어떤 오류가 나도 원래 답을 쓴다. (제출33·34 패키지와 같은 계산)"""
        self._a_changed = False  # A 규칙이 답을 바꿨는지(도전자 문이 A 규칙 결과를 건드리지 않게)
        idx = self._predict_index_base(name, g, ig, call_sign, ko_type, ko_flag, year)
        ts = self.train_ships
        if ts is None or call_sign is None:
            return idx
        try:
            cs = str(call_sign).strip()
            if not cs:
                return idx
            nm = unicodedata.normalize("NFC", "" if name is None else str(name))
            if self.ts_hangul_only and not is_hangul(nm):
                return idx
            exclude = set()
            cur = int(idx)
            for _ in range(self.ts_max_skip):
                known = ts.get(self.cat.ids[cur])
                if known is None or cs in known:
                    self.ts_changed += int(cur != idx)
                    self._a_changed = cur != idx
                    return cur
                exclude.add(cur)
                nxt = self._predict_index_base(name, g, ig, call_sign, ko_type, ko_flag, year, exclude=exclude)
                if nxt is None or int(nxt) in exclude:
                    return idx  # 같은 경로에서 다음 후보를 못 찾으면 원래 답
                cur = int(nxt)
            self.ts_changed += int(cur != idx)
            self._a_changed = cur != idx
            return cur
        except Exception:
            self.ts_errors += 1
            return idx

    def _predict_index_base(self, name, g, ig, call_sign=None, ko_type=None, ko_flag=None, year=None, exclude=None):
        """영어학습 v6 의 predict_index 그대로(exclude=None 이면 답이 한 글자도 같다). exclude 가 있으면 한글 경로에서 그 배들을 후보에서 뺀다.
        뺄 수 없는 경로(이름만 비상 방법, 총톤수 최근접)는 None 을 돌려준다."""
        name = "" if name is None else str(name)
        name = unicodedata.normalize("NFC", name)  # v3j: 자모가 풀어진 한글 이름도 글자 모양으로 묶는다(정상 이름은 그대로)
        if self.memory and call_sign:
            vid = self.memory.get(str(call_sign))
            if vid is not None:
                idx = self.cat.id2i.get(vid)
                if idx is not None and self._consistent(idx, g, ig):
                    return int(idx)
        if is_hangul(name):
            hp = self.p["hangul"]
            K = int(hp.get("K", 100))
            q = None
            if self.ct is not None and (g is not None or ig is not None):
                q = tailnum.query_info(name)  # 이 줄의 이름만 읽는다
                K = tailnum.recommended_K(q, base_K=K, wide_K=int(hp.get("K_wide", 300)))  # 숫자 낱말·로마 숫자 꼬리면 풀을 넓힘
            use_w = (self.word_ko is not None or self.want_trace) and q is not None
            extra_fn = None
            if use_w:  # v4a: 질문 낱말(소리 뼈대)을 가진 배를 총톤수 창 안에서 더 찾는다
                T = self.wt
                T.ensure_ko()
                qwords = wordx.ko_query_words(name, self.letter_names)
                mi = int((self.word_ko or {}).get("M_inject", 30))
                def extra_fn(cands, s1, mask):
                    self._ko_nref_last = int(mask.sum())
                    return wordx.ko_inject(T, self.cat, qwords, cands, mask, M=mi)
            self._ko_nref_last = None
            r = hangul_features(self.cat, name, g, ig, K=K, window=float(hp.get("window", 0.10)), extra_fn=extra_fn)
            if r is not None:
                ci, X = r
                nref = len(ci) if self._ko_nref_last is None else self._ko_nref_last
                if q is not None:
                    X = tailnum.patch_dig(X, self.ct, ci, q)  # 숫자 6열 + s1 을 통일한 값으로 바꾼 사본
                    X = np.hstack([X, self.tables.features(ci, ko_type, ko_flag, year, nref), tailnum.tail_columns(self.ct, ci, q)[:, :4]])  # 38 + 6 + 4 = 48
                    if self.chan is not None:  # v3c: 한글 소리 학습 특징 5열(이 줄의 이름과 읽기 전용 목록 인코딩만 쓴다)
                        X = np.hstack([X, chan.channel_features(self.chan, name, self.chan_enc.take(ci), nref)[:, self.ch_cols]])  # 48 + 5 = 53
                else:
                    X = np.hstack([X, self.tables.features(ci, ko_type, ko_flag, year)])  # v2 와 똑같음(44)
                if self._kr2_on and q is not None and self.chan is not None:  # 제출34: 도전자 계산 때만 다시 학습한 한글 가중치
                    s = linear_score(self.kr2, X)
                    if not np.isfinite(s).all():
                        raise ValueError("kr2 score")
                else:
                    s = linear_score(hp, X)
                if not exclude:
                    self._ko_last = (ci, s, X)
                if exclude:  # v4c-A: 뺄 배를 후보 줄에서 지우고(순서 유지) 같은 방식으로 다시 고른다. 총톤수 창 안 후보(nref)도 그만큼 줄인다
                    keep = ~np.isin(ci, np.fromiter(exclude, dtype=np.int64))
                    nref = int(keep[:nref].sum())
                    if nref == 0:
                        return None
                    ci, X, s = ci[keep], X[keep], s[keep]
                base = int(ci[int(np.argmax(s[:nref]))])
                if use_w:
                    Z = np.hstack([self._stage_cols(s, nref, X, self._ko_cols), wordx.ko_features(self.wt, self.cat, qwords, ci)])
                    if self.want_trace and not exclude:
                        self.last_trace = dict(lang="ko", ci=ci, Z=Z, nref=nref, base=base, rescue=None)
                    if self.word_ko is not None:
                        return int(ci[self._stage2_pick(self.word_ko, Z, s, nref)])
                return base
            if g is None and ig is None and name.strip():
                if self.nogt is not None:  # v3i: 총톤수가 둘 다 없는 한글 줄은 이름 후보 안에서 다시 고른다
                    return self._hangul_nogt(name, ko_type, ko_flag, year, exclude=exclude)
                if exclude:
                    return None
                return self._hangul_name_only(name)
            if exclude:
                return None
            return self._nearest_gt(g, ig)
        ep = self.p["english"]
        if self.en_ver in (2, 3, 6):  # v4c-영어학습2·3·6: 넓힌 후보를 학습 모델로 고른다. 이 경로에서 오류가 나면 아래 v4c 영어 경로로 간다
            r = self._en2_predict(name, g, ig, ko_type, ko_flag, year)
            if r is not None:
                return r
        use_w = self.word_en is not None or self.want_trace
        extra_fn = None
        if use_w:  # v4a: 질문 낱말(철자 1개 차이까지)을 가진 배를 총톤수 창 안에서 더 찾는다
            T = self.wt
            T.ensure_en()
            qw = wordx.en_words(name)
            mi = int((self.word_en or {}).get("M_inject", 40))
            win = float(ep.get("window", 0.10))
            extra_fn = lambda pool, vals: T.en_inject(qw, vals, win, pool, M=mi)
        self._last_nref = None
        ci, X = english_features(self.cat, name, g, ig, K=int(ep.get("K", 60)), window=float(ep.get("window", 0.10)),
                                 extra_fn=self._count_extra(extra_fn) if extra_fn else None)
        nref = len(ci) if self._last_nref is None else self._last_nref
        X = np.hstack([X, self.tables.features(ci, ko_type, ko_flag, year, nref)])
        s = linear_score(ep, X)
        base = int(ci[int(np.argmax(s[:nref]))])
        if self.en_ver == 1:  # v4c-영어학습: 지금 규칙 점수 상위 topm 척을 LightGBM 으로 다시 고른다(개명 구제는 아래 그대로)
            base = self._en_rank_pick(ci, X, s, nref, base)
        rj = None
        if self.rescue is not None:  # v3e: 문턱이 열린 줄(기본 후보 안에 철자 거리 2 이하인 배가 없고 기본 1등 확률 <= 0.5)만 구제. 아니면 None -> 기본 답
            rj = self._rescue_pick(name, g, ig, ci[:nref], X[:nref, self._osa_col], s[:nref], ko_type, ko_flag, year)
        if use_w:
            Z = np.hstack([self._stage_cols(s, nref, X, self._en_cols), T.en_features(name, ci, nref)])
            if self.want_trace:
                self.last_trace = dict(lang="en", ci=ci, Z=Z, nref=nref, base=base, rescue=rj)
            if self.word_en is not None:
                if rj is not None and self.word_en.get("rescue_first"):  # v4b: 개명 구제가 열린 줄은 v3j 처럼 구제 답을 쓴다
                    return rj
                j2 = int(ci[self._stage2_pick(self.word_en, Z, s, nref)])
                if rj is not None and j2 == base:  # 2차 점수가 v3j 와 같은 배를 고르면 v3j 처럼 개명 구제를 따른다
                    return rj
                return j2
        if rj is not None:
            return rj
        return base

    # ---------------------------------------------------------------- v4c-영어학습 도우미
    def _en_rank_pick(self, ci, X, s, nref, base):
        """지금 규칙 점수(s) 상위 topm 척의 특징으로 LightGBM 점수를 내어 가장 높은 배를 고른다.
        특징 순서·값은 학습 스크립트(analysis/en_rank.py)와 같다. 오류가 나면 지금 규칙의 1등(base)을 쓴다."""
        try:
            cfg = self.en_rank_cfg
            sr = s[:nref]
            order = np.argsort(-sr, kind="stable")[:int(cfg["topm"])]
            Z = X[order].astype(np.float32)
            if cfg["featset"] == "B":
                sc = sr[order]
                Z = np.hstack([Z, np.column_stack([sc, sc - sc.max(), np.arange(len(order))]).astype(np.float32)])
            p = self.en_rank.predict(Z, num_threads=1)
            return int(ci[order[int(np.argmax(p))]])
        except Exception:
            self.en_rank_errors += 1
            return base

    # ---------------------------------------------------------------- v4c-영어학습2 도우미
    def _en2_dup(self):
        """목록에서 정규화 이름이 같은 다른 배의 수(배마다). 목록만으로 정해지는 값이라 처음 한 번만 만든다."""
        if self._dup is None:
            cat = self.cat
            self._dup = np.array([len(cat.name_index.get(x, ())) - 1 if x else 0 for x in cat.nnames], dtype=np.float64)
        return self._dup

    def _en2_abbr_words(self, q):
        """질문 낱말 q(3글자 이상)의 약칭 짝이 될 목록 낱말 번호: q 로 시작하는 더 긴 낱말(앞에서 200개까지)과
        '첫 글자 + 모음(AEIOUY) 뺀 글자' 뼈대가 같은 낱말(4글자 이상). 표는 목록 낱말만으로 처음 한 번 만든다."""
        T = self.wt
        if len(q) < 3:
            return []
        sk = getattr(T, "_abbr_sk", None)
        if sk is None:
            sk = {}
            for i, w in enumerate(T.words):
                if len(w) >= 4:
                    sk.setdefault(w[0] + "".join(ch for ch in w[1:] if ch not in "AEIOUY"), []).append(i)
            T._abbr_sk = sk
        lo = bisect.bisect_left(T.words, q)
        hi = bisect.bisect_left(T.words, q + "\x7f")
        out = {j for j in range(lo, min(hi, lo + 200)) if len(T.words[j]) > len(q)}
        out.update(sk.get(q[0] + "".join(ch for ch in q[1:] if ch not in "AEIOUY"), ()))
        return sorted(out)

    def _en2_rank_owners(self, word_ids, excl, vals, qlen, k):
        """목록 낱말 번호들을 가진 배를 낱말 희귀도(idf) 합이 큰 순, 같으면 총톤수(없으면 이름 길이)가 가까운 순, 그다음 목록 앞쪽으로 k 척.
        excl(이미 후보인 배)은 뺀다."""
        cat, T = self.cat, self.wt
        parts, wts = [], []
        for j in word_ids:
            o = T.wown[j]
            if len(o) > 20000:
                continue
            parts.append(o)
            wts.append(np.full(len(o), T.idf[T.words[j]]))
        if not parts or k <= 0:
            return np.zeros(0, dtype=np.int64)
        idx = np.concatenate(parts)
        wt = np.concatenate(wts)
        keep = ~np.isin(idx, excl)
        idx, wt = idx[keep], wt[keep]
        if len(idx) == 0:
            return np.zeros(0, dtype=np.int64)
        u, inv = np.unique(idx, return_inverse=True)
        sc = np.round(np.bincount(inv, weights=wt), 9)
        if vals:
            cg = cat.gt[u]
            tie = np.full(len(u), 9.0)
            ok = cg > 0
            tie[ok] = np.min(np.vstack([np.abs(v - cg[ok]) / cg[ok] for v in vals]), axis=0)
        else:
            tie = np.abs(cat.nlen[u] - qlen).astype(np.float64)
        return u[np.lexsort((u, tie, -sc))[:k]].astype(np.int64)

    def _en2_extra(self, name, vals, pool, k_tok, k_glob, k_abbr=0):
        """기준 후보(pool) 뒤에 더할 배(총톤수 창과 상관없이 목록 전체에서, 이미 후보인 배는 뺀다):
        (가) 질문 낱말(철자 1개, 8글자 이상은 2개 차이까지)을 가진 배 k_tok 척, (나) 약칭 짝 낱말(_en2_abbr_words)을 가진 배 k_abbr 척,
        (다) 글자 구성(L1)이 가까운 배 k_glob 척. 반환: (목록 번호, 출처 2=낱말·3=약칭·1=글자, 출처 안 순위)."""
        cat = self.cat
        T = self.wt
        T.ensure_en()
        qn = norm_en(name)[:64]
        qlen = len(qn)
        qws = sorted(set(w for w in wordx.en_words(name) if len(w) >= 2))
        out, src = [np.asarray(pool, dtype=np.int64)], []
        tok = self._en2_rank_owners(sorted({j for q in qws for j in T.en_match_words(q)}), out[0], vals, qlen, k_tok)
        out.append(tok)
        src.append(np.full(len(tok), 2, dtype=np.int64))
        if k_abbr > 0:
            ab = self._en2_rank_owners(sorted({j for q in qws for j in self._en2_abbr_words(q)}), np.concatenate(out), vals, qlen, k_abbr)
            out.append(ab)
            src.append(np.full(len(ab), 3, dtype=np.int64))
        if k_glob > 0 and qlen:
            qc = {}
            for ch in qn:
                qc[ch] = qc.get(ch, 0) + 1
            qpairs = [(LIDX[ch], c) for ch, c in qc.items()]
            s = (_l1_from_counts(cat.cntT, slice(None), cat.nlen, qlen, qpairs) + 0.5 * np.abs(cat.nlen - qlen)).astype(np.float64)
            s[np.concatenate(out)] = np.inf
            k = min(k_glob, cat.n)
            top = np.argpartition(s, k - 1)[:k]
            top = top[np.isfinite(s[top])]
            top = top[np.lexsort((top, s[top]))]
            out.append(top.astype(np.int64))
            src.append(np.full(len(top), 1, dtype=np.int64))
        if not src:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        rank = np.concatenate([np.arange(len(x), dtype=np.int64) for x in out[1:]])
        return np.concatenate(out[1:]), np.concatenate(src), rank

    def _en2_table(self, name, g, ig, ko_type, ko_flag, year):
        """영어 줄 하나 → (ci, X, s, nref, rows, Z, src, rank). 학습 스크립트(analysis/en_rank2.py·en_rank3.py)도 이 함수를 그대로 쓴다.
        src·rank = rows 마다 출처(0 기준 후보, 1 글자, 2 낱말, 3 약칭)와 출처 안 순위(학습 때 v2 방식 후보만 골라 비교하는 데 쓴다).
        ci = 기준 후보(v4c 와 같음, 앞 nref 개) + 더한 후보, X·s = v4c 특징 34개·지금 규칙 점수(기준 후보 몫은 v4c 와 똑같다),
        rows = 학습 모델이 고를 줄(지금 규칙 상위 topm 기준 후보 + 더한 후보 전부), Z = 그 줄들의 특징 53개(EN2_FEATS)."""
        ep = self.p["english"]
        cfg = self.en_rank_cfg
        holder = {}

        def ex_fn(pool, vals):
            ex, src, rank = self._en2_extra(name, vals, pool, int(cfg["k_tok"]), int(cfg["k_glob"]), int(cfg.get("k_abbr", 0)))
            holder["src"], holder["rank"] = src, rank
            return ex

        K, win = int(ep.get("K", 60)), float(ep.get("window", 0.10))
        ci, X = english_features(self.cat, name, g, ig, K=K, window=win, extra_fn=ex_fn)
        src_ex = holder.get("src", np.zeros(0, dtype=np.int64))
        rank_ex = holder.get("rank", np.zeros(0, dtype=np.int64))
        nref = len(ci) - len(src_ex)
        X = np.hstack([X, self.tables.features(ci, ko_type, ko_flag, year, nref)])
        s = linear_score(ep, X)
        rj = None
        if int(cfg["version"]) >= 6 and self.rescue is not None:
            # v4c-영어학습6: 개명 구제의 답(v4c 와 같은 계산: 기준 후보·지금 규칙 점수)을 '최종 답'이 아니라 후보로 넣는다.
            # 후보에 없던 배면 같은 기준 후보로 특징을 다시 만들어 맨 뒤에 더한다(기준 후보의 특징은 그대로다).
            rj = self._rescue_pick(name, g, ig, ci[:nref], X[:nref, self._osa_col], s[:nref], ko_type, ko_flag, year)
            if rj is not None and not np.any(ci == rj):
                ex_plus = np.concatenate([ci[nref:], np.array([rj], dtype=np.int64)])
                ci, X = english_features(self.cat, name, g, ig, K=K, window=win, extra_fn=lambda pool, vals: ex_plus)
                src_ex = np.concatenate([src_ex, np.array([4], dtype=np.int64)])
                rank_ex = np.concatenate([rank_ex, np.array([0], dtype=np.int64)])
                X = np.hstack([X, self.tables.features(ci, ko_type, ko_flag, year, nref)])
                s = linear_score(ep, X)
        order = np.argsort(-s[:nref], kind="stable")[:int(cfg["topm"])]
        rows = np.concatenate([order, np.arange(nref, len(ci))])
        src = np.concatenate([np.zeros(len(order), dtype=np.int64), src_ex])
        rank = np.concatenate([np.arange(len(order), dtype=np.int64), rank_ex])
        if rj is not None and not np.any(ci[rows] == rj):  # 구제 답이 기준 후보 안에 있지만 상위 topm 밖이면 고를 줄에 넣는다(출처 4)
            rows = np.concatenate([rows, np.flatnonzero(ci == rj)[:1]])
            src = np.concatenate([src, np.array([4], dtype=np.int64)])
            rank = np.concatenate([rank, np.array([0], dtype=np.int64)])
        cr = ci[rows]
        self.wt.ensure_en()
        Wf = self.wt.en_features(name, cr, nref)
        Z = np.hstack([X[rows].astype(np.float32), Wf.astype(np.float32),
                       np.column_stack([src > 0, src == 1, src == 2, np.log1p(self._en2_dup()[cr]), self.cat.gt[cr] <= 0]).astype(np.float32)])
        if int(cfg["version"]) >= 3:  # v4c-영어학습3 특징 4개(EN3_FEATS 끝 4개)
            rel = X[rows, E_FEATS.index("rel")].astype(np.float64)
            if float(X[0, E_FEATS.index("gt_missing")]) > 0.5:  # 그 줄에 쓸 총톤수가 없으면 순위는 빈 값(NaN)
                trank, tclose = np.full(len(rows), np.nan), np.zeros(len(rows))
            else:
                trank, tclose = _rank(rel), (rel <= rel.min() + 1e-12).astype(np.float64)
            qw = wordx.en_words(name)
            cws = self.wt.cwords
            first = np.array([float(bool(qw) and bool(cws[c]) and cws[c][0] == qw[0]) for c in cr.tolist()])
            Z = np.hstack([Z, np.column_stack([src == 3, trank, tclose, first]).astype(np.float32)])
        if int(cfg["version"]) >= 6:  # v4c-영어학습6 특징 2개(EN6_FEATS 끝 2개)
            isr = (cr == rj) if rj is not None else np.zeros(len(rows), dtype=bool)
            Z = np.hstack([Z, np.column_stack([isr, np.full(len(rows), 0.0 if rj is None else 1.0)]).astype(np.float32)])
        return ci, X, s, nref, rows, Z, src, rank

    def _en2_predict(self, name, g, ig, ko_type, ko_flag, year):
        """넓힌 후보를 학습 모델로 고른다. 개명 구제는 v4c 와 똑같이(기준 후보·지금 규칙 점수로) 먼저 본다. 오류가 나면 None."""
        try:
            ci, X, s, nref, rows, Z = self._en2_table(name, g, ig, ko_type, ko_flag, year)[:6]
            if self.rescue is not None and self.en_ver < 6:  # 6부터는 개명 구제를 후보·특징으로만 쓴다(먼저 답을 정하지 않음)
                rj = self._rescue_pick(name, g, ig, ci[:nref], X[:nref, self._osa_col], s[:nref], ko_type, ko_flag, year)
                if rj is not None:
                    return rj
            p = np.mean([b.predict(Z, num_threads=1) for b in self.en_rank_list], axis=0)  # 모델 여러 개면 점수 평균
            return int(ci[rows[int(np.argmax(p))]])
        except Exception:
            self.en_rank_errors += 1
            return None

    # ---------------------------------------------------------------- v4a 도우미
    def _count_extra(self, fn):
        def wrap(pool, vals):
            self._last_nref = len(pool)
            return fn(pool, vals)
        return wrap

    def _stage2_pick(self, blk, Z, s, nref):
        """2차 점수로 고른 후보 위치. 문(gate_b, gate_c)이 있으면 '2차 점수에서 새 답이 v3j 답보다 gate_b + gate_c * (v3j 1·2등 점수 차이)
        보다 더 높을 때만' 바꾸고, 아니면 v3j 답(원래 후보 안 1등) 위치를 돌려준다."""
        u = linear_score(blk, Z)
        b = int(np.argmax(s[:nref]))
        j = int(np.argmax(u))
        if j == b or "gate_b" not in blk:
            return j
        ss = np.sort(s[:nref])[::-1]
        vm = float(ss[0] - ss[1]) if nref > 1 else 99.0
        if not float(u[j] - u[b]) > float(blk["gate_b"]) + float(blk.get("gate_c", 0.0)) * vm:
            return b
        # v4b 총톤수 보호(Z 의 3열 = 이름 거리, 4열 = 총톤수 상대 차이. 총톤수가 없으면 모든 후보 4열이 2.0)
        if "gate_d" in blk and float(Z[j, 4]) > float(Z[b, 4]) + float(blk["gate_d"]):
            return b  # 새 답이 v3j 답보다 총톤수가 더 멀면 안 바꿈
        if blk.get("no_gt_keep") and bool(np.all(Z[:, 4] >= 2.0)):
            return b  # 총톤수가 없는 줄은 안 바꿈
        if "keep_tau" in blk and float(Z[b, 3]) == 0.0 and float(Z[b, 4]) > float(blk["keep_tau"]):
            return b  # v3j 답 이름이 질문과 똑같고(이름 거리 0) 총톤수만 어긋나면 v3j 답을 지킴
        return j

    def _stage_cols(self, s, nref, X, cols):
        n = len(s)
        ex = np.zeros(n)
        ex[nref:] = 1.0
        return np.column_stack([s, s - s[:nref].max(), ex] + [X[:, c].astype(np.float64) for c in cols])

    def _rescue_pick(self, name, g, ig, ci, osa, s, ko_type, ko_flag, year):
        """개명 구제가 작동하면 목록 번호, 아니면 None. 구제 안에서 오류가 나면 기본 방식의 답을 쓰게 None 을 돌려준다(오류 횟수만 센다)."""
        try:
            cols = self._rc_cols
            return self.rescue.predict(name, g, ig, ci, osa, s, lambda pool: self.tables.features(pool, ko_type, ko_flag, year)[:, cols])
        except Exception:
            self.rescue_errors += 1
            return None


wordx.bind(sys.modules[__name__])
