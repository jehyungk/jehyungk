# -*- coding: utf-8 -*-
"""합친 패키지의 실행 코드 (평가 서버에서 자동 실행). build_merge.py 가 이 파일을 새 폴더의 script.py 로 복사한다.

data/test.csv 와 data/vessel_catalog.csv 를 읽어 output/submission.csv (열: sample_id, target_vessel_id)를 만든다.
- 한글 이름 줄: model/kr/ 에 통째로 넣은 '우리 한글 판' 패키지의 script.py 를 고치지 않고 그대로 돌린 답.
  (그 script.py 의 main() 을 부르되, 답 파일을 쓰는 함수만 가로채 답 목록을 받는다. 데이터 폴더는 이 파일이 찾은 곳을 넘긴다.)
- 영어(그 밖) 이름 줄: model/en/ 에 통째로 넣은 팀원 패키지의 matcher.py 를 'matcher_en' 이라는 이름으로 따로 읽어,
  팀원 script.py 와 똑같은 준비·똑같은 줄 호출로 낸 답.
- 한글/영어 줄 판별: 팀원 matcher 안의 규칙 그대로 = 이름(None 이면 빈 글자)을 NFC 로 맞춘 뒤 is_hangul
  ('가'~'힣' 글자가 하나라도 있으면 한글 줄). 호출부호 기억표(memory)가 켜져 있으면 이 규칙만으로 나눌 수 없으므로 멈춘다
  (지금 두 패키지 모두 꺼져 있다).
줄 독립: 두 길 모두 그 줄 자신의 값과 공식 목록·모델 파일의 숫자만 쓴다. 다른 줄의 답을 보지 않는다.
numpy, lightgbm(평가 서버 기본 설치)과 파이썬 기본 기능만 쓴다. 피클 파일 없음, 인터넷 안 씀.
화면에는 고정 문구와 걸린 시간, '없음/있음' 한 단어만 찍는다(평가 데이터 값·줄 수는 찍지 않는다).
"""
import csv
import hashlib
import importlib.util
import json
import os
import sys
import time
import unicodedata

BASE = os.path.dirname(os.path.abspath(__file__))
KR_DIR = os.path.join(BASE, "model", "kr")   # 우리 한글 판 패키지(script.py + model/)
EN_DIR = os.path.join(BASE, "model", "en")   # 팀원 패키지의 model 폴더 내용
EN_SIBLINGS = ("tailnum", "chan", "rename_rescue", "wordx")  # 팀원 matcher.py 가 맨 위에서 이름으로 읽는 같은 폴더 모듈


def find_data_dir():
    """팀원·우리 script.py 와 같은 순서로 data/ 와 open/ 과 현재 폴더를 찾아본다."""
    cwd = os.getcwd()
    for d in (os.path.join(BASE, "data"), os.path.join(cwd, "data"), os.path.join(BASE, "open"),
              os.path.join(cwd, "open"), BASE, cwd):
        if os.path.isfile(os.path.join(d, "test.csv")) and os.path.isfile(os.path.join(d, "vessel_catalog.csv")):
            return d
    raise FileNotFoundError("test.csv and vessel_catalog.csv not found")


def read_csv(path, need):
    """팀원 script.py 의 read_csv 와 같은 동작(utf-8-sig, 안 되면 cp949; 필요한 열이 없으면 멈춤)."""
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
    """빈 칸·None 은 None, 나머지는 앞뒤 공백을 뺀 글자(팀원 script.py 와 같음)"""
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


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_manifest():
    """build_merge.py 가 적어 둔 지문과 지금 파일이 같은지 본다(다른 판 파일이 섞이면 조용히 틀리지 않고 멈춘다)."""
    with open(os.path.join(BASE, "model", "merge_manifest.json"), "r", encoding="utf-8") as f:
        man = json.load(f)
    files = man.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("merge manifest is wrong")
    for rel, want in files.items():
        p = os.path.join(BASE, *rel.split("/"))
        if not os.path.isfile(p) or sha256_file(p) != want:
            raise ValueError("merge file does not match its fingerprint")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_kr(data_dir):
    """우리 한글 판 script.py 를 'kr_script' 로 읽어 main() 을 그대로 돌린다. 답 파일 쓰기만 가로채 (sample_id 목록, 답 목록)을 받는다.
    (그 script.py 는 맨 위에서 자기 model 폴더를 sys.path 앞에 넣고 'matcher' 를 읽는다 → 우리 matcher)"""
    ks = load_module("kr_script", os.path.join(KR_DIR, "script.py"))
    got = {}

    def capture(path, sample_ids, vessel_ids):
        got["ids"] = list(sample_ids)
        got["preds"] = list(vessel_ids)

    ks.find_data_dir = lambda: data_dir
    ks.write_submission = capture
    ks.main()
    if "preds" not in got:
        raise RuntimeError("kr path gave no answers")
    return got["ids"], got["preds"]


def load_en_matcher():
    """팀원 matcher.py 를 'matcher_en' 으로 읽는다. 같은 이름의 형제 모듈(tailnum·chan·rename_rescue·wordx)도 팀원 폴더의 것을
    따로 읽도록, 잠깐 sys.modules 에서 우리 쪽 것을 빼 두었다가 되돌린다(wordx 안의 '_M' 처럼 모듈 안 상태가 서로 섞이지 않게)."""
    saved = {k: sys.modules.pop(k) for k in EN_SIBLINGS if k in sys.modules}
    sys.path.insert(0, EN_DIR)
    try:
        me = load_module("matcher_en", os.path.join(EN_DIR, "matcher.py"))
    finally:
        en_norm = os.path.normcase(os.path.abspath(EN_DIR))
        sys.path[:] = [p for p in sys.path if os.path.normcase(os.path.abspath(p)) != en_norm]
        for k in EN_SIBLINGS:
            sys.modules.pop(k, None)
        sys.modules.update(saved)
    for k in EN_SIBLINGS:
        f = getattr(getattr(me, k, None), "__file__", None)
        if f is None or os.path.normcase(os.path.dirname(os.path.abspath(f))) != os.path.normcase(os.path.abspath(EN_DIR)):
            raise RuntimeError("en module isolation failed")
    return me


def is_korean_row(me, name):
    """팀원 matcher 의 _predict_index_base 와 같은 판별(이름을 NFC 로 맞춘 뒤 is_hangul)."""
    nm = unicodedata.normalize("NFC", "" if name is None else str(name))
    return bool(me.is_hangul(nm))


def run_en(me, data_dir, test, rows):
    """팀원 script.py main() 과 같은 준비, 같은 줄 호출. rows(영어 줄 위치)만 돌린다. 반환: {위치: 답}, 오류 줄 수, 목록 id 집합."""
    cat_rows = read_csv(os.path.join(data_dir, "vessel_catalog.csv"), ("vessel_id", "vessel_name"))
    params = me.load_params(os.path.join(EN_DIR, "params.json"))
    cat = me.Catalog([r["vessel_id"] for r in cat_rows], [r.get("vessel_name") for r in cat_rows],
                     [r.get("gross_tonnage") for r in cat_rows],
                     types=[r.get("vessel_type") for r in cat_rows], flags=[r.get("flag_name") for r in cat_rows])
    del cat_rows
    m = me.Matcher(cat, params)
    if m.memory is not None:
        raise RuntimeError("en memory table is on: merge rule not checked")
    use_cs = m.memory is not None or m.train_ships is not None  # 팀원 script.py 와 같은 식
    out = {}
    n_fail = 0
    for i in rows:
        r = test[i]
        try:
            idx = m.predict_index(r.get("vessel_name"), me.pos(r.get("gross_tonnage")),
                                  me.pos(r.get("international_gross_tonnage")),
                                  call_sign=clean(r.get("call_sign")) if use_cs else None,
                                  ko_type=clean(r.get("vessel_type")), ko_flag=clean(r.get("flag_name")),
                                  year=me.parse_year(r.get("arrival_year")))
            vid = cat.ids[idx]
        except Exception:  # 팀원 script.py 와 같이: 한 줄이 이상해도 전체가 멈추지 않게
            n_fail += 1
            vid = cat.ids[0]
        out[i] = vid
    return out, n_fail, set(cat.id2i)


def main():
    t0 = time.time()
    check_manifest()
    data_dir = find_data_dir()
    test = read_csv(os.path.join(data_dir, "test.csv"), ("sample_id", "vessel_name"))
    if any(c not in test[0] for c in ("gross_tonnage", "international_gross_tonnage", "flag_name", "vessel_type", "arrival_year")):
        print("warning ; optional column missing", flush=True)
    sample_ids = [r.get("sample_id") for r in test]

    kr_ids, kr_preds = run_kr(data_dir)  # 한글 판 패키지 전체(모든 줄)를 그대로 돌린다. 쓰는 것은 한글 줄 답뿐
    if kr_ids != sample_ids or len(kr_preds) != len(test):
        raise RuntimeError("kr path rows do not line up")
    print("merge kr path done ; seconds", round(time.time() - t0, 1), flush=True)

    me = load_en_matcher()
    en_rows = [i for i, r in enumerate(test) if not is_korean_row(me, r.get("vessel_name"))]
    en_out, n_fail_en, cat_ids = run_en(me, data_dir, test, en_rows)
    if en_rows and n_fail_en * 2 > len(en_rows):
        raise RuntimeError("most en rows failed to predict")
    print("merge en path done ; seconds", round(time.time() - t0, 1), flush=True)

    preds = [en_out[i] if i in en_out else kr_preds[i] for i in range(len(test))]
    if len(preds) != len(test) or any(v not in cat_ids for v in preds):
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
    print("merge saved ok ; en row errors", "none" if n_fail_en == 0 else "present",
          "; total seconds", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
