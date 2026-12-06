# -*- coding: utf-8 -*-
"""규칙 기반 로마자(영어 배 이름) -> 한글 외래어 표기 후보 변환기 (학습 없음, 외부 자료 없음, 파이썬 표준 라이브러리만).
구성: 낱말마다 여러 '읽기'(자주 쓰는 영어 낱말 손표기 / 영어 발음 규칙 / 로마자 그대로 읽기 / 한국어 로마자 / 일본어 로마자 / 중국어 병음 / 글자 이름)
      -> 소리 기호 목록 -> 한글 음절 조립(받침·'으' 넣기·ㄹㄹ 규칙). 이름 전체 후보 = 낱말 후보 조합 상위 몇 개.
손표기 낱말 목록은 작업자가 일반 영어 발음 지식으로 적은 것이고, 배 정답·외부 표를 옮긴 것이 아니다.
"""
import re
import unicodedata

# ------------------------------------------------------------------ 한글 조립
CHO = {"G": 0, "KK": 1, "N": 2, "D": 3, "TT": 4, "L": 5, "R": 5, "M": 6, "B": 7, "V": 7, "PP": 8, "S": 9, "SH": 9, "TH": 9,
       "SS": 10, "": 11, "NG": 11, "J": 12, "Z": 12, "ZH": 12, "JJ": 13, "CH": 14, "TS": 14, "K": 15, "T": 16, "P": 17, "F": 17,
       "H": 18, "DH": 3}
JUNG = {"a": 0, "ae": 1, "ya": 2, "yae": 3, "eo": 4, "e": 5, "yeo": 6, "ye": 7, "o": 8, "wa": 9, "wae": 10, "oe": 11, "yo": 12,
        "u": 13, "weo": 14, "we": 15, "wi": 16, "yu": 17, "eu": 18, "ui": 19, "i": 20}
JONG = {None: 0, "K": 1, "G": 1, "N": 4, "L": 8, "M": 16, "P": 17, "B": 17, "T": 19, "S": 19, "NG": 21}
GLIDE = {("Y", "a"): "ya", ("Y", "ae"): "yae", ("Y", "eo"): "yeo", ("Y", "e"): "ye", ("Y", "o"): "yo", ("Y", "u"): "yu",
         ("Y", "i"): "i", ("Y", "eu"): "eu", ("W", "a"): "wa", ("W", "ae"): "wae", ("W", "eo"): "weo", ("W", "o"): "weo",
         ("W", "e"): "we", ("W", "i"): "wi", ("W", "u"): "u", ("W", "eu"): "u"}
for _k in list(GLIDE):
    if GLIDE[_k] in ("ya", "yae", "yeo", "ye", "yo", "yu", "wa", "wae", "weo", "we", "wi"):
        pass
VOW = set(JUNG)
LONG = ":"     # 앞 모음이 긴 모음(받침 ㄱ·ㅂ 을 붙이지 않음)
BR = "|"       # 음절 경계(한국어·일본어·병음 읽기에서 씀)


def isv(t):
    return t in VOW


def _glide(g, v):
    return GLIDE.get((g, v), v)


SHG = {"a": "ya", "eo": "yeo", "o": "yo", "u": "yu", "e": "ye", "ae": "yae"}


def syllabify(toks, split_w=True):
    """소리 기호 목록 -> 음절 [초, 중, 종, 긴모음] 목록 (자음+모음 -> 한 음절, 남는 자음은 받침 또는 '으'를 붙임)."""
    out = []
    n = len(toks)
    i = 0
    fresh = True   # 경계 바로 뒤(앞 음절에 받침을 붙이면 안 됨)
    while i < n:
        t = toks[i]
        if t == BR:
            fresh = True
            i += 1
            continue
        if t == LONG:
            if out:
                out[-1][3] = True
            i += 1
            continue
        if isv(t):
            out.append([11, t, None, False])
            fresh = False
            i += 1
            continue
        nx = toks[i + 1] if i + 1 < n else None
        if t in ("Y", "W"):
            if nx is not None and isv(nx):
                out.append([11, _glide(t, nx), None, False])
                i += 2
            else:
                out.append([11, "i" if t == "Y" else "u", None, False])
                i += 1
            fresh = False
            continue
        j = i + 1
        gl = None
        if nx in ("Y", "W") and i + 2 < n and isv(toks[i + 2]):
            gl = nx
            nx = toks[i + 2]
            j = i + 2
        if nx is not None and isv(nx) and gl == "W" and split_w and t not in ("K", "G", "H", "KK", "NG", "CH", "J", "S", "SS"):
            if t in ("M", "N", "L") and out and not fresh and out[-1][2] is None:
                out[-1][2] = t
            else:
                out.append([CHO[t], "eu", None, False])
            fresh = False
            i += 1
            continue
        if nx is not None and isv(nx):
            v = nx if gl is None else _glide(gl, nx)
            if t == "SH" and gl is None:
                v = SHG.get(v, v)
            if t == "NG":
                if out and not fresh and out[-1][2] is None:
                    out[-1][2] = "NG"
                out.append([11, v, None, False])
            else:
                if t == "L" and out and not fresh and out[-1][2] is None:
                    out[-1][2] = "L"
                out.append([CHO[t], v, None, False])
            fresh = False
            i = j + 1
            continue
        prev = out[-1] if (out and not fresh and out[-1][2] is None) else None
        if t in ("M", "N", "NG", "L") and prev is not None:
            prev[2] = t
            i += 1
            continue
        if t in ("K", "P") and prev is not None and not prev[3] and prev[0] != -1 \
                and (nx is None or nx not in ("S", "Z", "L", "R", "W", "Y")) and prev[1] != "eu":
            prev[2] = t
            i += 1
            continue
        if t == "NG":
            out.append([11, "eu", "NG", False])
            fresh = False
            i += 1
            continue
        v = "i" if t in ("SH", "CH", "J", "ZH") else "eu"
        out.append([CHO[t], v, None, False])
        fresh = False
        i += 1
    return out


def compose(syls):
    return "".join(chr(0xAC00 + (c * 21 + JUNG[v]) * 28 + JONG[k]) for c, v, k, _ in syls)


def tok2h(toks, split_w=True):
    return compose(syllabify(toks, split_w))


# ------------------------------------------------------------------ 자주 쓰는 영어 낱말 손표기 (일반 발음 지식으로 작업자가 적음; 앞쪽이 먼저)
LEX_RAW = """
STAR 스타|OCEAN 오션|NEW 뉴|ACE 에이스|SEA 씨,시|GLORY 글로리|ARROW 애로우,애로|EAGLE 이글|SKY 스카이|SUN 선,썬|PACIFIC 퍼시픽,패시픽
SPIRIT 스피릿,스피리트|EVER 에버|BAY 베이|SILVER 실버|GRAND 그랜드|CHEM 켐|AFRICAN 아프리칸,아프리카|DELTA 델타|SUNNY 써니,서니|GOLDEN 골든
HOPE 호프|BLUE 블루|FORTUNE 포춘,포천|CRANE 크레인|ISLAND 아일랜드|LADY 레이디|NAVIGATOR 네비게이터,내비게이터|PEARL 펄|QUEEN 퀸|NORDIC 노르딕
TIGER 타이거|GREAT 그레이트|LAKE 레이크|GRACE 그레이스|BRAVE 브레이브|SEAWAYS 씨웨이즈|LUCKY 럭키|PIONEER 파이오니어,파이오니아|CLIPPER 클리퍼
GLOBAL 글로벌|LEADER 리더|ORIENTAL 오리엔탈|ASIAN 아시안,에이시안|VOYAGER 보이저,보이져|ANGEL 엔젤,에인절|HONOR 아너,오너|MOON 문|UNITY 유니티
HARMONY 하모니|PORT 포트|LION 라이언|VICTORY 빅토리|TRADER 트레이더|ROYAL 로얄,로열|PRINCESS 프린세스|MAPLE 메이플|RIVER 리버|PRIDE 프라이드
BULKER 벌커|SPRING 스프링|EXPRESS 익스프레스|RUBY 루비|PEACE 피스|MAGIC 매직|HAPPY 해피|SOUTHERN 서던|CROWN 크라운|ORCHID 오키드|AMBER 앰버
GREEN 그린|GALAXY 갤럭시,겔럭시|PHOENIX 피닉스|FAITH 페이스|MARITIME 마리타임|RICH 리치|MORNING 모닝|DIAMOND 다이아몬드|FAIR 페어|MERCURY 머큐리
HIGHWAY 하이웨이|VISION 비전|BULK 벌크|ROSE 로즈|DAWN 던|FEDERAL 페더럴|GULF 걸프|LOYALTY 로열티|LEGEND 레전드|FIRST 퍼스트|THE 더|ZENITH 제니스
EXPLORER 익스플로러|NOBLE 노블|FUTURE 퓨처|CHAMPION 챔피언|LUCK 럭|LIGHT 라이트|GEM 젬|CAPE 케이프|HAWK 호크|KING 킹|EASTERN 이스턴|WORLD 월드
WIND 윈드|FORCE 포스|ENDURANCE 인듀어런스|ENERGY 에너지|EAST 이스트|WEST 웨스트|NORTH 노스|SOUTH 사우스|TRIUMPH 트라이엄프|EMERALD 에메랄드
CAPTAIN 캡틴|CRIMSON 크림슨|SAPPHIRE 사파이어|BREEZE 브리즈|QUEST 퀘스트|HORIZON 호라이즌|PARK 파크|LILY 릴리|CHALLENGE 챌린지|JOY 조이
SUCCESS 석세스|MELODY 멜로디|CLEAN 클린|ONE 원|HERO 히어로|JUMBO 점보|WHITE 화이트|FREEDOM 프리덤|MARINER 마리너|JUSTICE 저스티스|KEY 키
WISDOM 위즈덤|WAVE 웨이브|LORD 로드|JOURNEY 저니|UNION 유니온|SYMPHONY 심포니|OASIS 오아시스|FRONTIER 프론티어|DESERT 데저트|SUNSHINE 선샤인
FOREST 포레스트|CRYSTAL 크리스탈|GUARD 가드|RED 레드|EQUITY 에쿼티|GLOBE 글로브|HARVEST 하베스트|ADVANCE 어드밴스|FLAGSHIP 플래그십|BLACK 블랙
BRIGHT 브라이트|SUNRISE 선라이즈|ROAD 로드|PRIME 프라임|CREST 크레스트|BRILLIANT 브릴리언트|POLAR 폴라|VAST 바스트|VENTURE 벤처|UNIVERSAL 유니버셜
SMILE 스마일|SOUND 사운드|FOREVER 포에버|MIGHTY 마이티|COURAGE 커리지|HILL 힐|DYNASTY 다이너스티|CENTURY 센추리|ENDEAVOR 엔데버|ENDEAVOUR 엔데버
LIBERTY 리버티|POWER 파워|PROSPERITY 프로스퍼리티|PROGRESS 프로그레스|DREAM 드림|CHEMIST 케미스트|CORAL 코랄,코럴|GAS 가스|NAVIGATION 내비게이션
MARINE 마린|TRUST 트러스트|TREASURE 트레저|ADVANTAGE 어드밴티지|DISCOVERY 디스커버리|ENTERPRISE 엔터프라이즈|WARRIOR 워리어
CONFIDENCE 컨피던스|INTEGRITY 인테그리티|ADMIRAL 애드미럴,어드미럴|MASTER 마스터|COMMANDER 커맨더|CARRIER 캐리어|SHIPPING 쉬핑,시핑|TANKER 탱커
SWAN 스완|BRIDGE 브리지|PRINCE 프린스|FAST 패스트|HONOUR 아너|HARBOUR 하버|HARBOR 하버|ATLANTIC 애틀랜틱,아틀란틱|BALTIC 발틱|ARCTIC 악틱
DRAGON 드래곤,드라곤|PELICAN 펠리컨|DOLPHIN 돌핀|FALCON 팔콘,팰컨|VIKING 바이킹|FRONT 프론트|BOW 보우,바우|WINNER 위너|WIN 윈|LINK 링크
OLYMPIC 올림픽|SPLENDOR 스플렌더|SPLENDOUR 스플렌더|COMPOSER 컴포저|COURIER 쿠리어|CARDINAL 카디널|SAFETY 세이프티|CHORUS 코러스|HUMBLE 험블
SAILOR 세일러|SUPER 슈퍼|NEPTUNE 넵튠|JUPITER 주피터|ORION 오리온|VENUS 비너스|PEGASUS 페가수스|SIRIUS 시리우스|POLARIS 폴라리스|APOLLO 아폴로
TRITON 트리톤|AQUARIUS 아쿠아리우스|GEMINI 제미니|COSMOS 코스모스|STELLAR 스텔라|STELLA 스텔라|NOVA 노바|SOLAR 솔라|LUNA 루나|AURORA 오로라
INFINITY 인피니티|ELITE 엘리트|WOLF 울프|LINE 라인|LINES 라인즈|TRANS 트랜스|PRESTIGE 프레스티지|MAJESTIC 머제스틱|STEEL 스틸|IRON 아이언
GOLD 골드|STONE 스톤|ROCK 록|RAINBOW 레인보우|CHAMP 챔프|OF 오브|AND 앤드|SAINT 세인트|MOUNT 마운트|CITY 시티|KNIGHT 나이트
FREEWAY 프리웨이|SPEEDWAY 스피드웨이|HUNTER 헌터|RANGER 레인저|PILOT 파일럿|SPEED 스피드|SWIFT 스위프트|ISLE 아일|COAST 코스트|COASTAL 코스탈
CONCORD 콩코드,콘코드|NAVI 네이비,나비|NAVY 네이비|CHEMI 케미|ENRICH 인리치|WAND 완드|BEIJING 베이징|SHANGHAI 상하이|TOKYO 도쿄|BUSAN 부산|SEOUL 서울
SINGAPORE 싱가포르|LONDON 런던|HOUSTON 휴스턴|DUBAI 두바이|HAMBURG 함부르크|OSAKA 오사카|KOBE 고베|CHINA 차이나|ASIA 아시아|AFRICA 아프리카
EUROPE 유럽|AMERICA 아메리카|INDIA 인디아|KOREA 코리아|JAPAN 재팬|MIAMI 마이애미|PANAMA 파나마|HANA 하나
GIANT 자이언트|ALLIANCE 얼라이언스|RESOLUTION 레졸루션|SOLUTION 솔루션|HORSE 호스|ROSA 로사|PETA 페타|HONEY 허니|DANDY 댄디
FORTE 포르테|SCORPIO 스콜피오|NAVE 네이브|BERGE 베르게|SPAR 스파|PAN 팬|SAN 산,샌|HOMER 호머|ALPHA 알파|BETA 베타|GAMMA 감마|OMEGA 오메가
REFLECTION 리플렉션|MERCHANT 머천트|MARVEL 마블|DOVE 도브|HERCULES 허큘리스|TITAN 타이탄|ATLAS 아틀라스|LEO 레오|PRIMA 프리마|AQUA 아쿠아
"""
LEX = {}
for _line in LEX_RAW.strip().split("\n"):
    for _it in _line.split("|"):
        _it = _it.strip()
        if _it:
            _w, _ks = _it.split(" ", 1)
            LEX[_w] = [k.strip() for k in _ks.split(",")]

LETTER = {"A": "에이", "B": "비", "C": "씨", "D": "디", "E": "이", "F": "에프", "G": "지", "H": "에이치", "I": "아이", "J": "제이", "K": "케이",
          "L": "엘", "M": "엠", "N": "엔", "O": "오", "P": "피", "Q": "큐", "R": "알", "S": "에스", "T": "티", "U": "유", "V": "브이",
          "W": "더블유", "X": "엑스", "Y": "와이", "Z": "제트"}


def letters_reading(w):
    return "".join(LETTER[c] for c in w.upper() if c in LETTER)


_CMAP = {"b": "B", "d": "D", "f": "F", "g": "G", "k": "K", "l": "L", "m": "M", "n": "N", "p": "P", "r": "R", "s": "S", "t": "T",
         "v": "V", "z": "Z", "j": "J", "q": "K"}


# ------------------------------------------------------------------ 로마자 그대로 읽기 (이탈리아·스페인·인도네시아·그리스·러시아 로마자 이름 흉내)
def latin_toks(w):
    w = w.lower()
    o = []
    i, n = 0, len(w)
    V = "aeiouy"
    while i < n:
        c = w[i]
        nx = w[i + 1] if i + 1 < n else ""
        nn = w[i + 2] if i + 2 < n else ""
        if c == nx and c not in V and c != "l":
            i += 1
            continue
        if c in "aeiou":
            o.append(c)
            i += 1
            continue
        if c == "y":
            if nx and nx in "aeiou":
                if o and not isv(o[-1]) and o[-1] not in ("Y", "W"):
                    o.append("i")
                o.append("Y")
            else:
                o.append("i")
            i += 1
            continue
        two = w[i:i + 2]
        if two in ("bh", "dh", "jh"):
            o.append({"bh": "B", "dh": "D", "jh": "J"}[two]); i += 2; continue
        if w[i:i + 3] == "sch":
            o.append("SH"); i += 3; continue
        if two in ("ch", "sh", "zh", "kh", "ph", "th", "gh", "ck"):
            o.append({"ch": "CH", "sh": "SH", "zh": "J", "kh": "H", "ph": "P", "th": "T", "gh": "G", "ck": "K"}[two]); i += 2; continue
        if two == "qu":
            o += ["K", "W"] if (nn and nn not in "ei") else ["K"]; i += 2; continue
        if two == "ll":
            o += ["L", "L"] if (nn and nn in V) else ["L"]; i += 2; continue
        if c == "n" and nx == "g" and (not nn or nn not in V):
            o.append("NG"); i += 2; continue
        if c == "h":
            if i > 0 and w[i - 1] in V and (not nx or nx not in V):
                i += 1
                continue
            o.append("H"); i += 1; continue
        if c == "x":
            o += ["K", "S"]; i += 1; continue
        if c == "c":
            o.append("S" if (nx and nx in "ei") else "K"); i += 1; continue
        if c == "w":
            o.append("W" if (nx and nx in V) else "u"); i += 1; continue
        if c in _CMAP:
            o.append(_CMAP[c])
        i += 1
    return o


# ------------------------------------------------------------------ 영어 발음 규칙
def _vgroup(w, i):
    j = i
    while j < len(w) and (w[j] in "aeiou" or (w[j] == "y" and (j + 1 >= len(w) or w[j + 1] not in "aeiou"))):
        j += 1
    return j


DIG = {"ai": ["e", "i"], "ay": ["e", "i"], "ee": ["i", LONG], "ea": ["i", LONG], "ie": ["i", LONG], "ei": ["e", "i"],
       "oa": ["o", LONG], "oo": ["u", LONG], "ou": ["a", "u"], "ow": ["o", "u"], "oi": ["o", "i"], "oy": ["o", "i"], "au": ["o", LONG],
       "aw": ["o", LONG], "ew": ["Y", "u", LONG], "eu": ["Y", "u"], "ue": ["u", LONG], "ui": ["u", "i"], "ia": ["i", "a"], "io": ["i", "o"],
       "iu": ["i", "u"], "eo": ["i", "o"], "oe": ["o", LONG], "ua": ["u", "a"], "uo": ["u", "o"], "iou": ["i", "eo"], "eau": ["o", LONG],
       "ae": ["e"], "uy": ["a", "i"], "ey": ["e", "i"]}


def english_toks(w, alt=0):
    """영어 철자 -> 소리 기호. alt=1 이면 애매한 모음에서 두 번째 선택."""
    w = w.lower()
    n = len(w)
    o = []
    V = "aeiou"
    silent_e = n >= 3 and w[-1] == "e" and w[-2] not in V
    nsyl = 0
    i = 0
    while i < n:
        c = w[i]
        rest = w[i:]
        nx = w[i + 1] if i + 1 < n else ""
        if i > 0 and rest in ("tion", "tions", "sion", "sions", "cian", "tian"):
            o += ["SH", "eo", "N"] + (["Z"] if rest.endswith("s") else [])  # SH 뒤 모음은 조립 때 ㅕ 로
            break
        if i > 0 and rest in ("ture", "tures"):
            o += ["CH", "eo"]
            break
        if i > 0 and rest in ("ous",):
            o += ["eo", "S"]
            break
        if rest == "le" and i > 0 and w[i - 1] not in V:
            o.append("L")
            break
        if rest == "e" and silent_e:
            break
        if rest == "es" and n >= 4 and w[i - 1] not in V:
            if o and o[-1] in ("S", "Z", "CH", "SH", "J"):
                o += ["i", "Z"]
            else:
                o.append("Z")
            break
        isvow = c in V or (c == "y" and i > 0 and not (nx and nx in V))
        if isvow:
            j = _vgroup(w, i)
            g = w[i:j]
            after = w[j:]
            first = nsyl == 0
            nsyl += 1
            if after.startswith("r") and (len(after) == 1 or after[1] not in "aeiouy" or after[1:] == "e"):
                if after[1:] == "e":
                    rr = {"a": ["e", "eo"], "i": ["a", "i", "eo"], "o": ["o", LONG], "u": ["Y", "u", "eo"], "e": ["i", "eo"]}.get(g, ["eo", LONG])
                    o += rr
                    break
                rr = {"a": ["a", LONG], "e": ["eo", LONG], "i": ["eo", LONG], "u": ["eo", LONG], "o": ["o", LONG], "y": ["eo", LONG],
                      "ea": ["i", "eo"], "ee": ["i", "eo"], "ai": ["e", "eo"], "oo": ["u", "eo"], "ou": ["a", "u", "eo"], "oa": ["o", LONG],
                      "ie": ["i", "eo"], "eo": ["i", "eo"], "io": ["i", "eo"], "ia": ["i", "eo"]}.get(g, ["eo", LONG])
                if g in ("a", "o") and not first and j + 1 == n:
                    rr = ["eo", LONG]
                o += rr
                i = j + 1
                continue
            magic = (len(g) == 1 and silent_e and len(after) >= 2 and after[0] not in "aeiouyrwx" and after[1] == "e" and len(after) == 2)
            if magic:
                o += {"a": ["e", "i"], "e": ["i", LONG], "i": ["a", "i"], "o": ["o", LONG], "u": ["Y", "u", LONG], "y": ["a", "i"]}[g]
                i = j
                continue
            if len(g) >= 2:
                if g == "ey" and j == n:
                    o += ["i", LONG]; i = j; continue
                if g in DIG:
                    if g == "ou" and alt:
                        o += ["u", LONG]
                    elif g == "ow" and alt:
                        o += ["a", "u"]
                    elif g == "ea" and alt:
                        o += ["e"]
                    else:
                        o += DIG[g]
                    i = j
                    continue
                if g[:2] in DIG:
                    o += DIG[g[:2]]
                    i += 2
                    continue
            v = g[0]
            final = j >= n
            closed = final or (j + 1 < n and w[j + 1] not in "aeiouy") or (j + 1 == n)
            if v == "a":
                if after[:2] in ("ll", "lt", "ld", "lk") and first:
                    o += ["o", LONG] if not alt else ["a"]
                elif i > 0 and w[i - 1] == "w" and not after.startswith(("g", "k", "ck", "x")):
                    o += ["o"]
                elif final:
                    o += ["a"]
                elif first and closed:
                    o += ["ae"] if not alt else ["a"]
                elif first:
                    o += ["e", "i"] if alt else ["a"]
                else:
                    o += ["eo"] if alt else ["a"]
            elif v == "e":
                if final:
                    o += ["i"]
                elif first and not closed and alt:
                    o += ["i"]
                else:
                    o += ["e"]
            elif v in ("i", "y"):
                if after.startswith("gh"):
                    o += ["a", "i"]
                    i = j + 2
                    continue
                if first and after[:2] in ("nd", "ld"):
                    o += ["a", "i"]
                elif v == "y" and n <= 3 and final:
                    o += ["a", "i"]
                elif first and not closed and n > 3 and alt:
                    o += ["a", "i"]
                else:
                    o += ["i"]
            elif v == "o":
                o += ["a"] if (first and closed and alt) else ["o"]
            elif v == "u":
                if first and closed and not (i > 0 and w[i - 1] in "rljs") and after[:2] not in ("ll", "sh"):
                    o += ["eo"] if not alt else ["u"]
                elif not closed and (i == 0 or w[i - 1] not in "rljs"):
                    o += ["Y", "u"]
                else:
                    o += ["u"]
            i = j
            continue
        two = w[i:i + 2]
        if c == nx:
            i += 1
            continue
        if w[i:i + 3] == "tch":
            o.append("CH"); i += 3; continue
        if two == "ch":
            o.append("K" if (w[i + 2:i + 3] in ("r", "l") and w[i + 2:i + 3]) or w[i + 2:i + 4] in ("em", "ar", "or") else "CH")
            i += 2
            continue
        if two == "sh":
            o.append("SH")
            i += 2
            continue
        if two == "ph":
            o.append("F"); i += 2; continue
        if two == "th":
            o.append("S" if i > 0 else "TH"); i += 2; continue
        if two == "gh":
            if i == 0:
                o.append("G")
            i += 2
            continue
        if two == "ck":
            o.append("K"); i += 2; continue
        if two == "qu":
            o += ["K", "W"]; i += 2; continue
        if two == "wh":
            o.append("W" if (i + 2 < n and w[i + 2] in "aeiouy") else "u"); i += 2; continue
        if two in ("kn", "wr", "gn") and i == 0:
            i += 1; continue
        if two == "mb" and i + 2 == n:
            o.append("M"); i += 2; continue
        if two == "ng":
            o.append("NG")
            i += 2
            if i < n and w[i] in "aeiouy" and not w[i:] in ("e", "es", "er", "ers", "y"):
                o.append("G")
            continue
        if two == "nk":
            o += ["NG", "K"]; i += 2; continue
        if c == "c":
            o.append("S" if (nx and nx in "eiy") else "K"); i += 1; continue
        if c == "g":
            o.append("J" if (nx and nx in "eiy" and i > 0) else "G"); i += 1; continue
        if c == "x":
            o += (["Z"] if i == 0 else ["K", "S"]); i += 1; continue
        if c == "y":
            o.append("Y"); i += 1; continue
        if c == "w":
            o.append("W" if (nx and nx in "aeiouy") else "u"); i += 1; continue
        if c == "h":
            if i > 0 and w[i - 1] in V and not (nx and nx in V):
                i += 1
                continue
            o.append("H"); i += 1; continue
        if c == "s" and 0 < i < n - 1 and w[i - 1] in V and nx in "aeiouy" and nx:
            o.append("Z"); i += 1; continue
        if c in _CMAP:
            o.append(_CMAP[c])
        i += 1
    return o


# ------------------------------------------------------------------ 한국어 로마자 (RR + 옛 표기 흉내)
KO_INIT = [("kk", "KK"), ("tt", "TT"), ("pp", "PP"), ("ss", "SS"), ("jj", "JJ"), ("ch", "CH"), ("sh", "S"), ("g", "G"), ("k", "G"),
           ("n", "N"), ("d", "D"), ("t", "T"), ("r", "R"), ("l", "R"), ("m", "M"), ("b", "B"), ("p", "P"), ("s", "S"), ("j", "J"),
           ("h", "H"), ("", "")]
KO_VOW = [("yeo", ["Y", "eo"]), ("you", ["Y", "u"]), ("yae", ["Y", "ae"]), ("wae", ["W", "ae"]), ("ae", ["ae"]), ("ya", ["Y", "a"]),
          ("eo", ["eo"]), ("ye", ["Y", "e"]), ("wa", ["W", "a"]), ("oe", ["oe"]), ("yo", ["Y", "o"]), ("oo", ["u"]), ("woo", ["u"]), ("wo", ["W", "eo"]),
          ("we", ["W", "e"]), ("wi", ["W", "i"]), ("yu", ["Y", "u"]), ("eu", ["eu"]), ("ui", ["ui"]), ("ee", ["i"]), ("a", ["a"]),
          ("e", ["e"]), ("o", ["o"]), ("u", ["u"]), ("i", ["i"])]
KO_FIN = [("ng", "NG"), ("k", "K"), ("g", "K"), ("n", "N"), ("l", "L"), ("m", "M"), ("p", "P"), ("b", "P"), ("t", "T"), ("", None)]


def _ko_syl_options(w, i):
    res = []
    n = len(w)
    for ini, it in KO_INIT:
        if not w.startswith(ini, i):
            continue
        a = i + len(ini)
        for vs, vt in KO_VOW:
            if not w.startswith(vs, a):
                continue
            b = a + len(vs)
            for fs, ft in KO_FIN:
                if not w.startswith(fs, b):
                    continue
                e = b + len(fs)
                if fs and fs != "ng" and e < n and w[e] in "aeiou":
                    continue
                pre = [it] if it else []
                post = [ft] if ft else []
                res.append((e, pre + vt + post, 1.0 + (0.5 if fs == "n" and e < n and w[e] == "g" else 0.0)))
                if vs == "u" and fs in ("ng", "n"):
                    res.append((e, pre + ["eo"] + post, 0.8))
                if vs == "you" and fs == "ng":
                    res.append((e, pre + ["Y", "eo"] + post, 0.7))
    return res


def korean_readings(w, maxn=2):
    w = w.lower()
    n = len(w)
    best = {0: [(0.0, [])]}
    for i in range(n):
        if i not in best:
            continue
        best[i] = sorted(best[i], key=lambda x: x[0])[:6]
        for e, toks, pen in _ko_syl_options(w, i):
            for sc, seq in best[i]:
                best.setdefault(e, []).append((sc + pen, seq + [toks]))
    if n not in best:
        return []
    out = []
    for sc, seq in sorted(best[n], key=lambda x: x[0]):
        h = "".join(tok2h(s, split_w=False) for s in seq)
        if h not in out:
            out.append(h)
        if len(out) >= maxn:
            break
    return out


KO_HINT = re.compile(r"(wang|eo|eu|ae|oo|yeo|yu|ung|ong|jin|hyun|kyung|young|woo|hae|dae|bang|sang|chang|gwang|kwang|heung|chun|cheon|il$|san$)")


# ------------------------------------------------------------------ 일본어 로마자
JA = {}
for _k, _h in [("kya", "캬"), ("kyu", "큐"), ("kyo", "쿄"), ("sha", "샤"), ("shu", "슈"), ("sho", "쇼"), ("shi", "시"), ("chi", "치"),
               ("cha", "차"), ("chu", "추"), ("cho", "초"), ("tsu", "쓰"), ("nya", "냐"), ("nyu", "뉴"), ("nyo", "뇨"), ("hya", "햐"),
               ("hyu", "휴"), ("hyo", "효"), ("mya", "먀"), ("myu", "뮤"), ("myo", "묘"), ("rya", "랴"), ("ryu", "류"), ("ryo", "료"),
               ("gya", "갸"), ("gyu", "규"), ("gyo", "교"), ("bya", "뱌"), ("byu", "뷰"), ("byo", "뵤"), ("pya", "퍄"), ("pyu", "퓨"),
               ("pyo", "표"), ("ja", "자"), ("ju", "주"), ("jo", "조"), ("ji", "지"), ("je", "제"), ("fu", "후"),
               ("ka", "카"), ("ki", "키"), ("ku", "쿠"), ("ke", "케"), ("ko", "코"), ("ga", "가"), ("gi", "기"), ("gu", "구"), ("ge", "게"),
               ("go", "고"), ("sa", "사"), ("su", "스"), ("se", "세"), ("so", "소"), ("za", "자"), ("zu", "즈"), ("ze", "제"), ("zo", "조"),
               ("ta", "타"), ("te", "테"), ("to", "토"), ("da", "다"), ("de", "데"), ("do", "도"), ("na", "나"), ("ni", "니"), ("nu", "누"),
               ("ne", "네"), ("no", "노"), ("ha", "하"), ("hi", "히"), ("he", "헤"), ("ho", "호"), ("ba", "바"), ("bi", "비"), ("bu", "부"),
               ("be", "베"), ("bo", "보"), ("pa", "파"), ("pi", "피"), ("pu", "푸"), ("pe", "페"), ("po", "포"), ("ma", "마"), ("mi", "미"),
               ("mu", "무"), ("me", "메"), ("mo", "모"), ("ya", "야"), ("yu", "유"), ("yo", "요"), ("ra", "라"), ("ri", "리"), ("ru", "루"),
               ("re", "레"), ("ro", "로"), ("wa", "와"), ("wo", "오"), ("a", "아"), ("i", "이"), ("u", "우"), ("e", "에"), ("o", "오")]:
    JA[_k] = _h
JA_INIT_PLAIN = {"카": "가", "키": "기", "쿠": "구", "케": "게", "코": "고", "타": "다", "테": "데", "토": "도", "캬": "갸", "큐": "규", "쿄": "교",
                 "치": "지", "차": "자", "추": "주", "초": "조"}


def _add_jong(s, jong):
    o = ord(s[-1]) - 0xAC00
    if o < 0 or o % 28:
        return None
    return s[:-1] + chr(0xAC00 + o + jong)


def japanese_readings(w):
    w = w.lower()
    n = len(w)
    out = []
    i = 0
    while i < n:
        if w[i] == "n" and (i + 1 == n or w[i + 1] not in "aeiouy"):
            if not out:
                return []
            t = _add_jong(out[-1], 4)
            if t is None:
                return []
            out[-1] = t
            i += 1
            continue
        if i + 1 < n and w[i] == w[i + 1] and w[i] in "kstpc":
            if not out:
                return []
            t = _add_jong(out[-1], 19)
            if t is None:
                return []
            out[-1] = t
            i += 1
            continue
        hit = None
        for L in (3, 2, 1):
            if w[i:i + L] in JA:
                hit = w[i:i + L]
                break
        if hit is None:
            return []
        if out and len(hit) == 1 and i > 0 and ((hit == "u" and w[i - 1] in "ou") or (hit == "o" and w[i - 1] == "o")):
            i += 1
            continue
        out.append(JA[hit])
        i += len(hit)
    if not out:
        return []
    a = "".join(out)
    b = JA_INIT_PLAIN.get(out[0], out[0]) + "".join(out[1:])
    return [a] if a == b else [a, b]


JA_HINT = re.compile(r"(yu$|sho|shu|kyu|maru|tsu|shi|chi|kyo|ryo|ryu|fuji|aki|hiro|yama|kawa|saki|moto|naka|taka|ichi|zaki|shima|ura$|ko$|ka$|ki$|mi$|ri$|ru$|ro$|to$|ta$|da$|ke$|ne$)")


# ------------------------------------------------------------------ 중국어 병음
PY_INIT = [("zh", "J"), ("ch", "CH"), ("sh", "S"), ("b", "B"), ("p", "P"), ("m", "M"), ("f", "P"), ("d", "D"), ("t", "T"), ("n", "N"),
           ("l", "R"), ("g", "G"), ("k", "K"), ("h", "H"), ("j", "J"), ("q", "CH"), ("x", "S"), ("r", "R"), ("z", "J"), ("c", "CH"),
           ("s", "S"), ("y", ""), ("w", ""), ("", "")]
PY_FIN = {"a": (["a"], ["a"]), "o": (["o"], ["o"]), "e": (["eo"], ["e"]), "i": (["i"], ["i"]), "u": (["u"], ["u"]), "v": (["W", "i"], ["Y", "u"]),
          "ai": (["a", BR, "i"], ["a", BR, "i"]), "ei": (["e", BR, "i"], ["e", BR, "i"]), "ao": (["a", BR, "o"], ["a", BR, "o"]),
          "ou": (["eo", BR, "u"], ["o", BR, "u"]), "an": (["a", "N"], ["a", "N"]), "en": (["eo", "N"], ["e", "N"]),
          "ang": (["a", "NG"], ["a", "NG"]), "eng": (["eo", "NG"], ["e", "NG"]), "ong": (["u", "NG"], ["o", "NG"]),
          "er": (["eo", "L"], ["eo", "L"]), "ia": (["Y", "a"], ["i", BR, "a"]), "ie": (["Y", "e"], ["i", BR, "e"]),
          "iao": (["Y", "a", BR, "o"], ["i", BR, "a", BR, "o"]), "iu": (["Y", "u"], ["i", BR, "u"]), "ian": (["Y", "e", "N"], ["i", BR, "a", "N"]),
          "in": (["i", "N"], ["i", "N"]), "iang": (["Y", "a", "NG"], ["i", BR, "a", "NG"]), "ing": (["i", "NG"], ["i", "NG"]),
          "iong": (["Y", "u", "NG"], ["i", BR, "o", "NG"]), "ua": (["W", "a"], ["u", BR, "a"]), "uo": (["W", "eo"], ["u", BR, "o"]),
          "uai": (["W", "a", BR, "i"], ["u", BR, "a", BR, "i"]), "ui": (["W", "e", BR, "i"], ["u", BR, "i"]), "uan": (["W", "a", "N"], ["u", BR, "a", "N"]),
          "un": (["u", "N"], ["u", "N"]), "uang": (["W", "a", "NG"], ["u", BR, "a", "NG"]), "ue": (["W", "e"], ["u", BR, "e"])}
PY_FIN_KEYS = sorted(PY_FIN, key=len, reverse=True)


def _py_syls(w):
    n = len(w)
    memo = {}

    def go(i):
        if i == n:
            return []
        if i in memo:
            return memo[i]
        for ini, it in PY_INIT:
            if not w.startswith(ini, i):
                continue
            a = i + len(ini)
            for f in PY_FIN_KEYS:
                if not w.startswith(f, a):
                    continue
                if ini == "" and i > 0:
                    continue
                if ini == "" and f in ("i", "u", "v", "in", "ing", "un", "ui", "iu", "ue", "ia", "ie", "iao", "ian", "iang", "iong", "ua", "uo", "uai", "uan", "uang"):
                    continue
                if ini in ("y", "w") and f[0] in ("i", "u", "v") and not (ini == "y" and f in ("i", "in", "ing", "u", "un", "uan", "ue")) and not (ini == "w" and f in ("u",)):
                    continue
                e = a + len(f)
                rest = go(e)
                if rest is not None:
                    memo[i] = [(ini, it, f)] + rest
                    return memo[i]
        memo[i] = None
        return None
    return go(0)


PY_STD_IN_POP = {"ia", "ian", "iang", "iao", "ie", "ua", "uan", "uang", "iu", "iong"}


def pinyin_readings(w):
    w = w.lower()
    syl = _py_syls(w)
    if not syl:
        return []
    res = []
    for k in (1, 0):
        toks = []
        for ini, it, f in syl:
            ft = list(PY_FIN[f][k if not (k == 1 and f in PY_STD_IN_POP) else 0])
            if ini in ("zh", "ch", "sh", "r", "z", "c", "s") and f == "i":
                ft = ["eu"] if k == 0 else ["i"]
            if ini in ("j", "q", "x", "y") and f in ("u", "un", "uan", "ue"):
                ft = {"u": ["W", "i"], "un": ["W", "i", "N"], "uan": ["W", "i", BR, "a", "N"], "ue": ["W", "e"]}[f] if k == 0 else \
                     {"u": ["Y", "u"], "un": ["Y", "u", "N"], "uan": ["Y", "u", BR, "a", "N"], "ue": ["Y", "u", BR, "e"]}[f]
                if ini == "y" and k == 0 and f == "u":
                    ft = ["W", "i"]
            if ini == "y":
                if f == "an":
                    ft = ["Y", "e", "N"] if k == 0 else ["Y", "a", "N"]
                elif f == "ou":
                    ft = ["Y", "u"]
                elif f == "e":
                    ft = ["Y", "e"]
                elif ft and ft[0] not in ("Y", "W", "i"):
                    ft = ["Y"] + ft
            if ini == "w":
                if f == "ei":
                    ft = ["W", "e", BR, "i"]
                elif f == "o":
                    ft = ["W", "eo"]
                elif f == "en":
                    ft = ["W", "eo", "N"]
                elif ft and ft[0] not in ("u", "W"):
                    ft = ["W"] + ft
            if ini in ("zh", "ch", "sh", "j", "q", "x") and ft and ft[0] == "Y" and k == 0:
                ft = ft[1:]
            pre = [it] if it else []
            if k == 0 and ini == "z":
                pre = ["JJ"]
            if k == 0 and ini == "s":
                pre = ["SS"]
            toks += pre + ft + [BR]
        res.append(tok2h(toks, split_w=(k == 1)))
    out = []
    for r in res:
        if r not in out:
            out.append(r)
    return out


PY_HINT = re.compile(r"(ua|ie|iu|ia|^you$|x|q|zh|iao|iang|uang|ian|ui|uo|ao|ei$|eng|ong$|ang$|^[bcdfghjklmnpqrstwxyz]h?[aeiou]n?g?$)")

VOWELS = set("AEIOU")


def word_candidates(w):
    """낱말 하나 -> [(한글, 벌점)] (벌점 작을수록 앞)."""
    W = w.upper()
    lw = w.lower()
    c = []

    def add(h, p):
        if not h or not all("가" <= ch <= "힣" for ch in h):
            return
        for k, (hh, pp) in enumerate(c):
            if hh == h:
                if p < pp:
                    c[k] = (h, p)
                return
        c.append((h, p))
    inlex = W in LEX
    if not inlex and len(W) >= 6:
        for k in range(2, len(W) - 1):
            a, b = W[:k], W[k:]
            if a in LEX and b in LEX:
                add(LEX[a][0] + LEX[b][0], 0.1)
            elif a in LEX and len(b) >= 3 and len(a) >= 3:
                bc = word_candidates(b)
                if bc:
                    add(LEX[a][0] + bc[0][0], 0.5)
            elif b in LEX and len(a) >= 3 and len(b) >= 3:
                ac = word_candidates(a)
                if ac:
                    add(ac[0][0] + LEX[b][0], 0.5)
    if inlex:
        for k, h in enumerate(LEX[W]):
            add(h, 0.3 * k)
    nv = sum(ch in VOWELS for ch in W)
    if nv == 0 or len(W) == 1:
        add(letters_reading(W), 0.1)
    elif len(W) <= 4 and not inlex and not re.fullmatch(r"[BCDFGHJKLMNPRSTVWZ]?H?[AEIOU]{1,2}[BCDFGKLMNPRSTVXZ]?G?", W):
        add(letters_reading(W), 0.5)
    elif len(W) <= 4 and not inlex:
        add(letters_reading(W), 1.5)
    ko = korean_readings(lw)
    ja = japanese_readings(lw)
    py = pinyin_readings(lw)
    en0 = tok2h(english_toks(lw, 0))
    en1 = tok2h(english_toks(lw, 1))
    la = tok2h(latin_toks(lw))
    ko_hint = bool(ko) and bool(KO_HINT.search(lw))
    ja_hint = bool(ja) and bool(JA_HINT.search(lw))
    py_hint = bool(py) and (bool(PY_HINT.search(lw)) or (len(lw) <= 4 and not inlex))
    if "oo" in lw:
        py_hint = False
    english_look = bool(re.search(r"(th|gh|ck|ee|oo|ea|ow|ay|wh|[^aeiou]e$|[^aeiou]y$|er$|ing$|tion$|ness$|ful$|ship$|land$|wood$|ight)", lw))
    base = 0.6 if inlex else 0.0
    if py_hint:
        for k, h in enumerate(py):
            add(h, base + 0.2 + 0.3 * k)
    if ko_hint:
        for k, h in enumerate(ko):
            add(h, base + 0.25 + 0.4 * k)
    if ja_hint:
        for k, h in enumerate(ja):
            add(h, base + 0.2 + 0.4 * k)
    if english_look:
        add(en0, base + 0.4)
        add(la, base + 0.9)
        add(en1, base + 1.0)
    else:
        add(la, base + 0.4)
        add(en0, base + 0.6)
        add(en1, base + 1.1)
    if py and not py_hint:
        add(py[0], base + 1.0)
    if ko and not ko_hint:
        add(ko[0], base + 1.2)
    if ja and not ja_hint:
        add(ja[0], base + 1.0)
    c.sort(key=lambda x: x[1])
    return c


_ROMAN = {"II", "III", "IV", "VI", "VII", "VIII", "IX", "XI", "XII"}
_NUMW = {"ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE", "TEN"}


def name_words(name):
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"\b[Nn][Oo]\.?\s*\d+", " ", s)
    toks = re.findall(r"[A-Za-z]+", s)
    out = []
    for k, t in enumerate(toks):
        u = t.upper()
        if u in _ROMAN or (u in ("I", "V", "X") and k == len(toks) - 1 and len(toks) >= 2):
            continue
        if u in _NUMW and k == len(toks) - 1 and len(toks) >= 2:
            continue
        out.append(t)
    return out


_WC = {}


def word_cands_cached(w):
    k = w.upper()
    r = _WC.get(k)
    if r is None:
        r = word_candidates(k)
        _WC[k] = r
    return r


def transliterate(name, topn=3, sep=""):
    """대소문자가 섞인 이름에서 2~5글자 모두 대문자 낱말은 글자 이름 읽기를 먼저 둔다(목록 이름 모양). 모두 대문자 이름은 낱말 모양으로만 판단."""
    s = str(name)
    mixed = any(ch.islower() for ch in s) and any(ch.isupper() for ch in s)
    hy = set(m.upper() for m in re.findall(r"-([AEIOUaeiou])(?![A-Za-z])", s))
    ws = name_words(name)
    beams = [(0.0, "")]
    for k, w in enumerate(ws):
        wc = list(word_cands_cached(w)[:4])
        if mixed and w.isupper() and 2 <= len(w) <= 5 and w not in LEX:
            lr = letters_reading(w)
            wc = [(lr, 0.0)] + [x for x in wc if x[0] != lr]
        if len(w) == 1 and w.upper() in hy:
            wc = [({"A": "아", "E": "에", "I": "이", "O": "오", "U": "우"}[w.upper()], 0.0)] + wc
        if not wc:
            continue
        nb = []
        for sc, s0 in beams:
            for h, p in wc:
                nb.append((sc + p, s0 + (sep if s0 else "") + h))
        nb.sort(key=lambda x: x[0])
        beams = nb[:max(topn * 3, 8)]
    out = []
    for sc, s0 in beams:
        if s0 and s0 not in out:
            out.append(s0)
        if len(out) >= topn:
            break
    return out


def _transliterate_old(name, topn=3, sep=""):
    """영어 이름 -> 한글 후보 목록(앞쪽이 더 그럴듯함). 낱말 후보 조합을 벌점 합으로 줄 세움."""
    ws = name_words(name)
    beams = [(0.0, "")]
    for k, w in enumerate(ws):
        wc = word_cands_cached(w)[:4]
        if not wc:
            continue
        nb = []
        for sc, s in beams:
            for h, p in wc:
                nb.append((sc + p, s + (sep if s else "") + h))
        nb.sort(key=lambda x: x[0])
        beams = nb[:max(topn * 3, 8)]
    out = []
    for sc, s in beams:
        if s and s not in out:
            out.append(s)
        if len(out) >= topn:
            break
    return out


# ------------------------------------------------------------------ 자모 비교
def jamo(s):
    o = []
    for ch in s:
        c = ord(ch) - 0xAC00
        if 0 <= c < 11172:
            a, r = divmod(c, 588)
            b, k = divmod(r, 28)
            o.append(a)
            o.append(100 + b)
            if k:
                o.append(200 + k)
    return o


def edit(a, b):
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return max(n, m)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ai != b[j - 1]))
        prev = cur
    return prev[m]


def sim(a, b):
    ja, jb = jamo(a), jamo(b)
    L = max(len(ja), len(jb))
    return 1.0 - edit(ja, jb) / L if L else 0.0
