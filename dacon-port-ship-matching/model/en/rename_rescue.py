# -*- coding: utf-8 -*-
"""v3e: 영어(그 밖) 이름 줄의 '개명(이름이 바뀐 배)' 구제 모듈. numpy 와 파이썬 기본 기능만 쓴다. matcher 는 import 하지 않는다(서로 부르는 순환을 막기 위해).

무엇을 하나
  기록의 배 이름이 공식 목록의 이름과 '철자 오타'가 아니라 '이름이 바뀐 경우'일 때(예: 기록 HAFNIA MERLIN -> 목록 BW Merlin) 정답 배를 찾아 준다.
  기본 방식(matcher.py)은 철자가 비슷한 배 60척만 후보로 삼아서, 이름이 많이 바뀐 배는 정답이 후보에 아예 들지 못한다. 이 모듈은 세 가지를 한다.
  1. 문턱(둘 다 만족할 때만 작동): (가) 기본 후보 60척 안에 철자 거리(OSA) 2 이하인 배가 하나도 없다(오타는 글자 2개 이내라는 사실에 근거).
     (나) 기본 방식 자신이 1등 후보에 거는 확률(후보 60척 안의 softmax 확률)이 0.5 이하다 = 기본 방식도 확신하지 못한다.
     (나)는 오타가 늘어난 스트레스 시험에서 (가)만으로는 정답을 맞히던 오타 줄까지 건드려 해로웠기 때문에 더했다.
     그 밖의 줄에서는 아무 것도 하지 않으므로 기본 방식의 답이 한 글자도 바뀌지 않는다.
  2. 후보 넓히기: 기본 후보에 (a) 기록 총톤수와 거의 같은(±0.15%) 목록 배 (b) 기록 낱말을 이름에 가진 배(총톤수 ±6% 안)를 더한다.
  3. 다시 점수 매기기: 이름 정보가 약한 상황에 맞춘 18개 특징(희귀 낱말 겹침, 총톤수 구간, 선종·국적 호환 등)을 선형 점수로 합쳐 가장 높은 배를 고른다.
     가중치는 모수 파일(params.json)의 "rescue" 블록에 있고, 학습은 '가짜 개명 줄'(보통 줄의 이름만 바꾼 것)로만 했다.

규칙: 한 줄의 결과는 그 줄의 입력값(이름, 총톤수 2개, 선종, 국적, 연도) + 공식 목록 + 모수 파일의 숫자만으로 정해진다. 다른 줄이나 시험 전체 분포는 쓰지 않는다.
  파일 열기·출력·피클 파일·네트워크 없음. 목록에서 한 번 만드는 색인(낱말 색인 등)은 줄과 무관하다.
"""
import re
import unicodedata

import numpy as np

VERSION = 1
GATE_MIN_OSA = 3.0          # 기본 후보 안 최소 철자 거리가 이 값 이상이면 개명으로 보고 구제를 시도
GATE_MAX_PTOP = 0.5         # 그리고 기본 방식의 1등 후보 확률이 이 값 이하일 때만(= 기본 방식도 확신 못 할 때만)
NEAR_TON = 1.5e-3           # 총톤수 '거의 같음' 범위(상대 오차 ±0.15%)
K_TON = 60                  # 총톤수가 가장 가까운 후보 최대 개수
WIN_TOK = 0.06              # 낱말 색인 후보에 거는 총톤수 범위(±6%)
PER_TOK = 15                # 낱말 하나당 가져올 후보 최대 개수
MIN_TOK_LEN = 3             # 후보를 찾는 데 쓰는 낱말의 최소 길이
TON_EDGES = (6e-4, 1e-2, 3e-2, 5.5e-2)   # 총톤수 상대 오차 구간 경계(정확히 같음은 따로)

FEATS = ["sh_idf", "sh_fq", "sh_fc", "un_q", "fz_idf", "osa_norm", "tri_jacc", "prefix_ratio", "suffix_ratio", "dlen",
         "dig_ne", "ton_exact", "ton_le6e4", "ton_le1e2", "ton_le3e2", "ton_le55e3", "T", "F"]
N_STATIC = 16               # 앞 16개는 줄과 목록만으로 정해지는 특징, 뒤 2개(T, F)는 선종·국적 호환(matcher 의 Tables 가 계산)
COMPAT_SRC = ["type_lp", "flag_lp"]      # T, F 는 matcher.EXTRA_FEATS 의 이 두 열이다(matcher 가 이름으로 찾아 넘긴다)


def consts():
    """모수 파일에 같이 적어 두고 시작할 때 코드의 값과 대조하는 상수들"""
    return dict(gate_min_osa=GATE_MIN_OSA, gate_max_ptop=GATE_MAX_PTOP, near_ton=NEAR_TON, k_ton=K_TON, win_tok=WIN_TOK, per_tok=PER_TOK,
                min_tok_len=MIN_TOK_LEN, ton_edges=list(TON_EDGES))


# ------------------------------------------------------------------ 작은 도구 (matcher 의 같은 이름 함수와 똑같은 계산; 일치는 시험으로 확인)
_LET = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
_TOK_RE = re.compile(r"[A-Z0-9]+")


def norm_en(s):
    """대문자로 바꾸고 알파벳·숫자만 남김(악센트 제거)"""
    s = unicodedata.normalize("NFKD", str(s)).upper()
    return "".join(ch for ch in s if ch in _LET)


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
    """질문 글자별로 그 글자가 있는 자리를 비트로 표시한 표 (matcher.py 의 같은 이름 함수와 같다)"""
    peq = {}
    for i, ch in enumerate(q):
        peq[ch] = peq.get(ch, 0) | (1 << i)
    return peq


def osa_bits(peq, m, text):
    """osa_distance(q, text) 와 같은 값(v3h 속도 개선). 비트 병렬 방식(Hyyrö 2003, 이웃 글자 맞바꾸기 포함). peq=_peq(q), m=len(q) (1 이상).
    matcher.py 의 osa_bits 와 같은 식이다(이 모듈은 matcher 를 import 하지 않으므로 복사해 둠)."""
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


def osa_fast(a, b):
    """osa_distance(a, b) 와 같은 값(비트 병렬)"""
    if not a:
        return len(b)
    return osa_bits(_peq(a), len(a), b)


def _grams(s, width):
    if len(s) < width:
        return frozenset((s,)) if s else frozenset()
    return frozenset(s[i:i + width] for i in range(len(s) - width + 1))


def tokens_of(name):
    """이름 -> 대문자 알파벳·숫자 낱말 목록 (악센트 제거, 한 글자 낱말은 버림)"""
    s = unicodedata.normalize("NFKD", str(name)).upper()
    return [t for t in _TOK_RE.findall(s) if len(t) >= 2]


# ------------------------------------------------------------------ 목록에서 한 번만 만드는 색인 (줄과 무관, 약 0.5초)
class RescueIndex:
    """낱말 색인(낱말 -> 그 낱말을 이름에 가진 배 번호들)과 낱말 희귀도(IDF). 목록 이름만 쓴다."""

    def __init__(self, cat):
        n = cat.n
        self.n = n
        toks = [tuple(dict.fromkeys(tokens_of(nm))) for nm in cat.names]
        self.tokset = [frozenset(t) for t in toks]
        df = {}
        for ts in self.tokset:
            for t in ts:
                df[t] = df.get(t, 0) + 1
        self.logn = float(np.log(n + 1.0))
        self.idf = {t: float(np.log((n + 1.0) / (c + 1.0))) for t, c in df.items()}
        self.idf_max = self.logn                       # 목록에 없는 낱말의 희귀도
        self.tok_idf_sum = np.array([sum(self.idf[t] for t in ts) for ts in self.tokset], dtype=np.float64)
        inv = {}
        for i, ts in enumerate(self.tokset):
            for t in ts:
                if len(t) >= MIN_TOK_LEN:
                    inv.setdefault(t, []).append(i)
        self.inv = {t: np.array(v, dtype=np.int64) for t, v in inv.items()}

    def w_idf(self, t):
        return self.idf.get(t, self.idf_max)


# ------------------------------------------------------------------ 1. 문턱
def base_top_prob(base_score):
    """기본 방식 점수(선형 점수) 배열 -> 1등 후보의 softmax 확률 = 1 / sum(exp(점수 - 최고 점수))"""
    s = np.asarray(base_score, dtype=np.float64)
    with np.errstate(all="ignore"):   # 값이 이상해도(NaN 등) 경고를 화면에 내지 않는다. 비교가 거짓이 되어 문턱이 닫힌다.
        return float(1.0 / np.exp(s - s.max()).sum())


def gate_open(base_osa, base_score):
    """(가) 기본 후보들의 철자 거리(OSA) 최소값이 GATE_MIN_OSA 이상이고 (나) 기본 방식 1등 확률이 GATE_MAX_PTOP 이하이면 True.
    값이 이상하면(NaN 등) 비교가 거짓이 되어 닫힌다 = 기본 방식의 답을 쓴다."""
    if base_osa is None or len(base_osa) == 0 or base_score is None or len(base_score) != len(base_osa):
        return False
    return bool(float(np.min(base_osa)) >= GATE_MIN_OSA and base_top_prob(base_score) <= GATE_MAX_PTOP)


# ------------------------------------------------------------------ 2. 후보 넓히기
def rescue_pool(cat, ri, qtoks, vals, base_pool):
    """기본 후보 + 총톤수 거의 같은 배(최대 K_TON) + 기록 낱말을 가진 배(낱말마다 최대 PER_TOK)"""
    parts = [np.asarray(base_pool, dtype=np.int64)]
    lo = min(vals) / (1.0 + NEAR_TON)
    hi = max(vals) / (1.0 - NEAR_TON)
    a = int(np.searchsorted(cat.sorted_gt, lo, "left"))
    b = int(np.searchsorted(cat.sorted_gt, hi, "right"))
    cand = cat.order[a:b]
    if len(cand):
        cg = cat.gt[cand]
        if len(cand) > K_TON:
            rel = np.min([np.abs(v - cg) / cg for v in vals], axis=0)
            cand = cand[np.argsort(rel, kind="stable")[:K_TON]]
        parts.append(cand)
    wlo = min(vals) / (1.0 + WIN_TOK)
    whi = max(vals) / (1.0 - WIN_TOK)
    for t in qtoks:
        if len(t) < MIN_TOK_LEN:
            continue
        arr = ri.inv.get(t)
        if arr is None:
            continue
        gg = cat.gt[arr]
        arr = arr[(gg >= wlo) & (gg <= whi)]
        if len(arr) > PER_TOK:
            cg = cat.gt[arr]
            rel = np.min([np.abs(v - cg) / cg for v in vals], axis=0)
            arr = arr[np.argsort(rel, kind="stable")[:PER_TOK]]
        if len(arr):
            parts.append(arr)
    return np.unique(np.concatenate(parts))


# ------------------------------------------------------------------ 3. 특징
def _tok_close(t, u):
    """오타 수준으로 닮은 두 낱말의 유사도(0~1). 길이 5 이상, 글자 1개(길이 9 이상이면 2개) 이내 차이만 인정."""
    lt, lu = len(t), len(u)
    if lt < 5 or lu < 5 or abs(lt - lu) > 2:
        return 0.0
    d = osa_fast(t, u)
    lim = 2 if max(lt, lu) >= 9 else 1
    if d > lim:
        return 0.0
    return 1.0 - d / float(max(lt, lu))


def static_features(cat, ri, name, g, ig, pool, qtoks):
    """선종·국적 호환(T, F)을 뺀 16개 특징 (이름 11 + 총톤수 구간 5). 이 줄의 입력값과 목록만 쓴다."""
    m = len(pool)
    qn = norm_en(name)[:64]
    qlen = len(qn)
    qs = set(qtoks)
    sq = sum(ri.w_idf(t) for t in qs)
    qtri = _grams(qn, 3)
    X = np.zeros((m, N_STATIC), dtype=np.float64)
    peq = _peq(qn) if qlen else None
    for r, c in enumerate(pool):
        cs = ri.tokset[c]
        sh = qs & cs
        s_sh = sum(ri.w_idf(t) for t in sh)
        sc = ri.tok_idf_sum[c]
        fz = 0.0
        un_q = [t for t in qs if t not in cs]
        if un_q:
            un_c = [u for u in cs if u not in qs]
            if un_c:
                for t in un_q:
                    best = 0.0
                    for u in un_c:
                        s = _tok_close(t, u)
                        if s > best:
                            best = s
                    if best > 0.0:
                        fz += ri.w_idf(t) * best
        cn = cat.nnames[c]
        osa = len(cn) if qlen == 0 else osa_bits(peq, qlen, cn)  # v3h: osa_distance(qn, cn) 와 같은 값
        mx = max(qlen, len(cn), 1)
        p = 0
        for x, y in zip(qn, cn):
            if x != y:
                break
            p += 1
        s_ = 0
        for x, y in zip(reversed(qn), reversed(cn)):
            if x != y:
                break
            s_ += 1
        ct = cat.trigrams(c)
        tri = (len(qtri & ct) / len(qtri | ct)) if (qtri and ct) else 0.0
        X[r, 0] = s_sh / 10.0
        X[r, 1] = s_sh / sq if sq > 0 else 0.0
        X[r, 2] = s_sh / sc if sc > 0 else 0.0
        X[r, 3] = (sq - s_sh) / 10.0
        X[r, 4] = fz / 10.0
        X[r, 5] = osa / float(mx)
        X[r, 6] = tri
        X[r, 7] = p / float(mx)
        X[r, 8] = s_ / float(mx)
        X[r, 9] = abs(len(cn) - qlen) / float(mx)
    qdig = "|".join(re.findall(r"\d+", str(name)))
    qid = cat.dstr_id.get(qdig, -1)
    X[:, 10] = (cat.dig_ids[pool] != qid).astype(np.float64)
    cg = cat.gt[pool]
    vals = [v for v in (g, ig) if v is not None]
    rel = np.full(m, 2.0)
    exact = np.zeros(m, dtype=bool)
    for v in vals:
        rel = np.minimum(rel, np.abs(v - cg) / np.maximum(cg, 1.0))
        exact |= (cg == v)
    rel = np.where(cg > 0, rel, 2.0)
    e0, e1, e2, e3 = TON_EDGES
    X[:, 11] = exact
    X[:, 12] = (~exact) & (rel <= e0)
    X[:, 13] = (rel > e0) & (rel <= e1)
    X[:, 14] = (rel > e1) & (rel <= e2)
    X[:, 15] = (rel > e2) & (rel <= e3)
    return X


# ------------------------------------------------------------------ 모수 블록과 한 줄 처리
def make_block(mean, scale, coef, note=""):
    """학습 결과 -> 모수 파일에 넣을 dict"""
    return dict(version=VERSION, enabled=True, feats=list(FEATS), compat=list(COMPAT_SRC), consts=consts(),
                mean=[float(v) for v in mean], scale=[float(v) for v in scale], coef=[float(v) for v in coef], note=note)


class Rescue:
    """모수 블록(params["rescue"])과 목록으로 만든 구제기. 배치가 코드와 어긋나면 만들 때 ValueError 로 멈춘다(조용히 틀린 답을 내지 않게)."""

    def __init__(self, cat, block, index=None):
        if not isinstance(block, dict):
            raise ValueError("rescue block must be a dict")
        if block.get("version") != VERSION:
            raise ValueError("rescue block version does not match the code")
        if list(block.get("feats", [])) != FEATS or list(block.get("compat", [])) != COMPAT_SRC:
            raise ValueError("rescue parameter layout does not match the feature layout")
        if block.get("consts") != consts():
            raise ValueError("rescue constants do not match the code")
        for k in ("mean", "scale", "coef"):
            if len(block.get(k, [])) != len(FEATS):
                raise ValueError("rescue parameter layout does not match the feature layout")
        self.enabled = bool(block.get("enabled", True))
        self.mean = np.asarray(block["mean"], dtype=np.float64)
        self.scale = np.asarray(block["scale"], dtype=np.float64)
        self.coef = np.asarray(block["coef"], dtype=np.float64)
        if not (np.all(np.isfinite(self.mean)) and np.all(np.isfinite(self.scale)) and np.all(np.isfinite(self.coef)) and np.all(self.scale > 0)):
            raise ValueError("rescue parameters must be finite and scale positive")
        self.cat = cat
        # v3h 속도 개선: 낱말 색인은 목록 이름만으로 정해지는 값이라, 구제가 처음 필요할 때(문턱이 열린 줄) 만들어도 답이 같다. 시작 때 약 0.2초를 쓰지 않는다.
        self._ri = index
        if index is not None and index.n != cat.n:
            raise ValueError("rescue index does not match the catalog")

    @property
    def ri(self):
        if self._ri is None:
            self._ri = RescueIndex(self.cat)
        return self._ri

    def scores(self, name, g, ig, base_pool, compat_fn):
        """구제 점수 계산(문턱 검사 없이). (후보 풀, 점수 배열) 또는 None(총톤수가 둘 다 없음)."""
        vals = [v for v in (g, ig) if v is not None]
        if not vals:                      # 총톤수가 둘 다 없으면 구제하지 않는다
            return None
        qtoks = tokens_of(name)
        pool = rescue_pool(self.cat, self.ri, qtoks, vals, base_pool)
        Xs = static_features(self.cat, self.ri, name, g, ig, pool, qtoks)
        Xc = np.asarray(compat_fn(pool), dtype=np.float64)
        X = np.hstack([Xs, Xc])
        return pool, ((X - self.mean) / self.scale) @ self.coef

    def predict(self, name, g, ig, base_pool, base_osa, base_score, compat_fn):
        """개명 구제. 작동 조건이 안 맞으면 None (= 기본 방식의 답을 그대로 쓰라는 뜻).
        작동하면 목록 번호를 돌려준다. base_osa·base_score 는 기본 후보 배열과 같은 순서의 철자 거리·기본 점수.
        compat_fn(pool) 은 (len(pool) x 2) 선종·국적 호환(T, F) 배열을 돌려주는 함수."""
        if not self.enabled or not gate_open(base_osa, base_score):
            return None
        r = self.scores(name, g, ig, base_pool, compat_fn)
        if r is None:
            return None
        pool, z = r
        # v3j: 점수가 거의 같은(1e-9 이내) 후보가 여럿이면 목록 번호가 앞선 쪽을 고른다(계산기가 달라도 같은 답).
        top = np.flatnonzero(z >= z.max() - 1e-9)
        return int(pool[int(top[0]) if top.size else int(np.argmax(z))])  # 비교가 안 되는 값(NaN)이면 예전 방식 그대로
