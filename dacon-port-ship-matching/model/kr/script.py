# -*- coding: utf-8 -*-
"""항만 문제해결 AI 공모전 - 추론 코드 (평가 서버에서 자동 실행).

data/test.csv 와 data/vessel_catalog.csv 를 읽어 output/submission.csv (열: sample_id, target_vessel_id)를 만든다.
numpy 와 파이썬 기본 기능만 쓰고, 학습 결과는 model/params.json 의 숫자를 쓴다(피클 파일 없음, 인터넷 안 씀).
한 줄의 예측은 그 줄의 입력값(이름, 총톤수 2개, 국적, 선종, 입항 연도)과 공식 제공 데이터에서 배운 숫자만 쓴다.
화면(로그)에는 평가 데이터에서 나온 값(줄 수, 이름, 통계 등)을 찍지 않는다. 고정 문구와 걸린 시간만 찍는다
(예외: 줄 오류가 있었는지 '없음/있음' 한 단어, 선택 열이 빠졌는지 고정 경고 한 줄).
"""
import csv
import hashlib
import json
import os
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "model"))
import matcher  # noqa: E402


def find_data_dir():
    """안내 글에 data/ 와 open/ 이 섞여 있어서, 두 이름과 현재 폴더를 모두 찾아본다."""
    cwd = os.getcwd()
    for d in (os.path.join(BASE, "data"), os.path.join(cwd, "data"), os.path.join(BASE, "open"),
              os.path.join(cwd, "open"), BASE, cwd):
        if os.path.isfile(os.path.join(d, "test.csv")) and os.path.isfile(os.path.join(d, "vessel_catalog.csv")):
            return d
    raise FileNotFoundError("test.csv 와 vessel_catalog.csv 가 함께 있는 폴더(data/)를 찾지 못했어요")


def read_csv(path, need):
    """csv 를 읽는다. 꼭 필요한 열(need)이 없으면 조용히 틀린 답을 내지 않도록 멈춘다."""
    last = None
    rows = None
    for enc in ("utf-8-sig", "cp949"):
        try:
            with open(path, "r", encoding=enc, newline="") as f:
                rows = list(csv.DictReader(f))
            break
        except UnicodeDecodeError as exc:
            last = exc
    if rows is None:
        raise last
    if not rows:
        raise RuntimeError("empty csv file: " + os.path.basename(path))
    missing = [c for c in need if c not in rows[0]]
    if missing:
        raise RuntimeError("required column missing in " + os.path.basename(path) + ": " + ",".join(missing))
    return rows


def clean(v):
    """빈 칸·None 은 None, 나머지는 앞뒤 공백을 뺀 글자"""
    if v is None:
        return None
    v = str(v).strip()
    return v if v and v.lower() != "nan" else None


def write_submission(path, sample_ids, vessel_ids):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["sample_id", "target_vessel_id"])
        for a, b in zip(sample_ids, vessel_ids):
            w.writerow([a, b])


KR7_CFG = {"version": int, "M": int, "N": int, "win": float, "k": int, "lam": float, "dlt": float, "mu": float, "keep_exact": bool}
KR7_FILES = {"kr7.py", "br2.py", "gate_cd.py", "translit.py"}


def load_kr7(cat):
    """제출44: model/kr7.json 이 있으면 '음역 상위 k 표기 점수 + 소리 모델 갈래 3 후보 + 문'(kr7.py)을 켠다. 없거나 enabled=false 면 제출34 와 같다(None).
    kr7.json 의 모양, 네 파일(kr7.py·br2.py·gate_cd.py·translit.py)의 바이트 sha256, 설정값(키·형·범위)이 하나라도 어긋나면 조용히 끄지 않고 ValueError 로 멈춘다."""
    mdir = os.path.join(BASE, "model")
    path = os.path.join(mdir, "kr7.json")
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        k = json.load(f)
    if (not isinstance(k, dict) or set(k) != {"version", "enabled", "name", "files", "cfg"} or k.get("version") != 1
            or not isinstance(k.get("enabled"), bool) or k.get("name") != "kr7" or not isinstance(k.get("files"), dict)
            or set(k["files"]) != KR7_FILES or not isinstance(k.get("cfg"), dict)):
        raise ValueError("kr7 settings are missing or wrong")
    for fn, want in sorted(k["files"].items()):
        with open(os.path.join(mdir, fn), "rb") as f:
            if not isinstance(want, str) or hashlib.sha256(f.read()).hexdigest() != want:
                raise ValueError("kr7 file does not match its fingerprint")
    c = k["cfg"]
    if set(c) != set(KR7_CFG) or any(type(c[x]) is not t for x, t in KR7_CFG.items()):
        raise ValueError("kr7 settings are missing or wrong")
    if (c["version"] != 1 or not (1 <= c["M"] <= 50) or not (0 <= c["N"] <= 50) or not (0.0 < c["win"] < 1.0)
            or c["k"] not in (1, 3, 5) or not (0.0 <= c["lam"] <= 100.0) or not (0.0 < c["dlt"] <= 1.0)
            or not (0.0 <= c["mu"] <= 1.0) or c["keep_exact"] is not True):
        raise ValueError("kr7 settings are missing or wrong")
    if not k["enabled"]:
        return None
    import kr7  # noqa: E402  (지문을 확인한 뒤에만 읽는다)
    for mod, fn in ((kr7, "kr7.py"), (kr7.br2, "br2.py"), (kr7.G, "gate_cd.py"), (kr7.T, "translit.py"), (kr7.br2.G, "gate_cd.py")):
        if os.path.normcase(os.path.abspath(mod.__file__)) != os.path.normcase(os.path.join(mdir, fn)):
            raise ValueError("kr7 file does not match its fingerprint")
    return dict(mod=kr7, cfg=dict(c), errors=0, changed=0)


def kr7_apply(kr7o, m, name, g, ig, ko_type, ko_flag, year, idx):
    """제출44: predict_index 바로 뒤(마지막 한글 1차 점수 상태를 씀). 바꿀 조건이 아니면 idx 그대로, 계산 오류면 그 줄은 제출34 답(idx)."""
    if kr7o is None:
        return idx
    try:
        if m._ko_last is None or getattr(m, "_a_changed", False):
            return idx
        cg = float(m.cat.gt[int(idx)])
        if any(v is not None and float(v) == cg for v in (g, ig)):
            return idx
        c = kr7o["cfg"]
        mod = kr7o["mod"]
        f = mod.features7(m, name, g, ig, idx, c["M"], c["N"], c["win"], c["k"], ko_type, ko_flag, year)
        r = mod.decide7(f, c["k"], c["N"], c["lam"], c["dlt"], c["mu"])
        if r is None:
            return idx
        if int(r) != int(idx):
            kr7o["changed"] += 1
        return int(r)
    except Exception:
        kr7o["errors"] += 1
        return idx


def main():
    t0 = time.time()
    data_dir = find_data_dir()
    test = read_csv(os.path.join(data_dir, "test.csv"), ("sample_id", "vessel_name"))
    # v3j: 선택 열의 이름이 어긋나면 품질이 조용히 떨어지므로, 로그에 고정 경고 한 줄만 남긴다(열 이름·값은 찍지 않는다)
    if any(c not in test[0] for c in ("gross_tonnage", "international_gross_tonnage", "flag_name", "vessel_type", "arrival_year")):
        print("warning ; optional column missing", flush=True)
    cat_rows = read_csv(os.path.join(data_dir, "vessel_catalog.csv"), ("vessel_id", "vessel_name"))
    params = matcher.load_params(os.path.join(BASE, "model", "params.json"))
    cat = matcher.Catalog([r["vessel_id"] for r in cat_rows], [r.get("vessel_name") for r in cat_rows],
                          [r.get("gross_tonnage") for r in cat_rows],
                          types=[r.get("vessel_type") for r in cat_rows], flags=[r.get("flag_name") for r in cat_rows])
    del cat_rows  # v3j: 목록 줄 7만 8천 개짜리 사전 모음은 더 안 쓰므로 메모리를 돌려준다(답은 같다)
    m = matcher.Matcher(cat, params)
    kr7o = load_kr7(cat)  # 제출44: 음역 상위 k + 갈래 3 + 문(설정·지문이 어긋나면 여기서 멈춤)
    # 호출부호는 학습 결과 파일에서 '호출부호 조회'를 켜 둔 경우에만 읽는다(이 꾸러미는 꺼져 있다)
    use_cs = m.memory is not None or m.train_ships is not None  # 제출30: train 배 호출부호 표가 켜져 있으면 호출부호를 읽는다
    print("ready ; seconds", round(time.time() - t0, 1), flush=True)
    print("en6", "on" if m.en6 is not None else "off", flush=True)  # 제출33: 영어 고르기 v6 재구성이 켜졌는지(고정 문구만)
    print("kr2", "on" if m.kr2 is not None else "off", flush=True)  # 제출34: 다시 학습한 한글 순위 가중치가 켜졌는지(고정 문구만)
    print("kr7", "on" if kr7o is not None else "off", flush=True)  # 제출44: 음역 상위 k + 갈래 3 + 문이 켜졌는지(고정 문구만)

    sample_ids = [r.get("sample_id") for r in test]
    preds = []
    n_fail = 0
    last_print = time.time()
    for r in test:
        try:
            idx = m.predict_index(r.get("vessel_name"), matcher.pos(r.get("gross_tonnage")),
                                  matcher.pos(r.get("international_gross_tonnage")),
                                  call_sign=clean(r.get("call_sign")) if use_cs else None,
                                  ko_type=clean(r.get("vessel_type")), ko_flag=clean(r.get("flag_name")),
                                  year=matcher.parse_year(r.get("arrival_year")))
            if kr7o is not None:  # 제출44: predict_index 바로 뒤. 오류면 그 줄은 제출34 답
                idx = kr7_apply(kr7o, m, r.get("vessel_name"), matcher.pos(r.get("gross_tonnage")),
                                matcher.pos(r.get("international_gross_tonnage")), clean(r.get("vessel_type")),
                                clean(r.get("flag_name")), matcher.parse_year(r.get("arrival_year")), idx)
            vid = cat.ids[idx]
        except Exception:  # 한 줄이 이상해도 전체가 멈추지 않게
            n_fail += 1
            vid = cat.ids[0]
        preds.append(vid)
        if time.time() - last_print >= 30:  # 줄 수 대신 시간으로만 진행 상황을 알린다
            last_print = time.time()
            print("working ; seconds", round(last_print - t0, 1), flush=True)

    if n_fail * 2 > len(test):  # 절반 넘게 실패하면 답이 쓸모없으니 조용히 넘어가지 않고 멈춘다
        raise RuntimeError("most rows failed to predict")
    if len(preds) != len(test) or any(v not in cat.id2i for v in preds):
        raise RuntimeError("prediction check failed")
    out_path = os.path.join(BASE, "output", "submission.csv")
    cwd_out = os.path.join(os.getcwd(), "output", "submission.csv")
    saved = False
    try:
        write_submission(out_path, sample_ids, preds)
        saved = True
    except Exception:
        if os.path.abspath(cwd_out) == os.path.abspath(out_path):
            raise
    if os.path.abspath(cwd_out) != os.path.abspath(out_path):
        try:
            write_submission(cwd_out, sample_ids, preds)
            saved = True
        except Exception:
            if not saved:
                raise
    # 화면 글자 설정 때문에 오류가 나지 않도록 영어·숫자만 출력한다(경로·평가 데이터 값은 출력하지 않음)
    print("saved ok ; row errors", "none" if n_fail == 0 else "present", "; total seconds", round(time.time() - t0, 1), flush=True)
    print("en6 errors", "none" if m.en6_errors == 0 else "present", flush=True)  # 제출33: en6 경로 안 오류가 있었는지(있었던 줄은 v1 판 영어 답을 씀)
    print("kr2 errors", "none" if m.kr2_errors == 0 else "present", flush=True)  # 제출34: kr2 점수 오류가 있었는지(있었던 줄은 제출33 한글 가중치를 씀)
    if kr7o is not None:
        print("kr7 errors", "none" if kr7o["errors"] == 0 else "present", flush=True)  # 제출44: 오류가 있었던 줄은 제출34 답


if __name__ == "__main__":
    main()
