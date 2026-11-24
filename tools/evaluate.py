"""검증 실험: '웹캠만으로 거북목을 감지할 수 있는가'를 숫자로 확인한다.

데이터 폴더 구조 (사진 또는 짧은 영상 모두 가능)
    data/experiment/<사람>/<front|side>/calib/   바른 자세 (기준 자세 등록용)
    data/experiment/<사람>/<front|side>/good/    바른 자세 (평가용, calib와 다른 시간에 촬영)
    data/experiment/<사람>/<front|side>/bad/     거북목 자세 (평가용)

비교하는 두 방법
    개인 기준: 그 사람의 calib 자료로 기준을 만든다 (우리 방식)
    고정 기준: 모든 사람의 calib 자료를 합쳐 하나의 기준을 만든다 (모두에게 같은 기준)

실행 예
    python tools/evaluate.py data/experiment --mode front
    python tools/evaluate.py data/experiment --mode side --annotate
결과: results/ 폴더에 보고서(.md)와 사진별 상세(.csv) 저장
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from posture.calibration import KEYS  # noqa: E402
from posture.config import FRONT, MODES, Settings  # noqa: E402
from posture.metrics import compute_features, posture_score  # noqa: E402
from posture.overlay import draw  # noqa: E402
from posture.pose import PoseEstimator  # noqa: E402
from posture.session import resize_to  # noqa: E402

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
LABELS = ("calib", "good", "bad")


@dataclass
class Item:
    person: str
    label: str
    source: str
    rgb: np.ndarray


def iter_frames(path: Path, every_sec: float):
    """사진이면 1장, 영상이면 every_sec 간격으로 프레임을 돌려준다."""
    ext = path.suffix.lower()
    if ext in IMAGE_EXT:
        bgr = cv2.imread(str(path))
        if bgr is not None:
            yield path.name, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif ext in VIDEO_EXT:
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        step = max(1, int(round(fps * every_sec)))
        i = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if i % step == 0:
                yield f"{path.name}#{i / fps:.1f}s", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            i += 1
        cap.release()


def load(root: Path, mode: str, every_sec: float) -> list[Item]:
    items = []
    for person_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for label in LABELS:
            folder = person_dir / mode / label
            if not folder.is_dir():
                continue
            for f in sorted(folder.iterdir()):
                for name, rgb in iter_frames(f, every_sec):
                    items.append(Item(person_dir.name, label, f"{label}/{name}", rgb))
    return items


def rate(num: int, den: int) -> str:
    return f"{num / den * 100:.0f}% ({num}/{den})" if den else "-"


def evaluate(root: Path, mode: str, settings: Settings, out_dir: Path, every_sec: float, annotate: bool) -> Path:
    est = PoseEstimator()
    items = load(root, mode, every_sec)
    if not items:
        raise SystemExit(f"{root} 아래에서 <사람>/{mode}/(calib|good|bad) 자료를 찾지 못했습니다.")

    rows = []
    for it in items:
        rgb = resize_to(it.rgb, settings.max_width)
        h, w = rgb.shape[:2]
        f = compute_features(est.detect(rgb), mode, w, h, settings)
        rows.append({"item": it, "features": f, "rgb": rgb})
    est.close()

    keys = KEYS[mode]
    persons = sorted({r["item"].person for r in rows})
    personal = {}
    for p in persons:
        calib = [r["features"].values for r in rows if r["item"].person == p and r["item"].label == "calib" and r["features"].ok]
        if len(calib) >= 3:
            personal[p] = {k: statistics.median(c[k] for c in calib) for k in keys}
    all_calib = [r["features"].values for r in rows if r["item"].label == "calib" and r["features"].ok]
    if not all_calib:
        raise SystemExit("calib 자료에서 자세가 하나도 인식되지 않았습니다. 카메라 위치를 확인하세요.")
    fixed = {k: statistics.median(c[k] for c in all_calib) for k in keys}

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"eval_{mode}_{stamp}.csv"
    detail = []
    for r in rows:
        it, f = r["item"], r["features"]
        rec = {"person": it.person, "label": it.label, "source": it.source, "detected": f.ok, "reason": f.reason}
        for name, base in (("personal", personal.get(it.person)), ("fixed", fixed)):
            if f.ok and base:
                sc = posture_score(f.values, base, mode, settings).value
                rec[f"score_{name}"] = round(sc, 3)
                rec[f"pred_{name}"] = "bad" if sc >= settings.bad_on else "good"
            else:
                rec[f"score_{name}"] = rec[f"pred_{name}"] = ""
        rec.update({k: round(f.values[k], 4) for k in keys if f.ok})
        detail.append(rec)
        if annotate and f.ok and it.label != "calib":
            pred = rec["pred_personal"] or "unknown"
            img = draw(r["rgb"], f, "good" if pred == "good" else "alert", f"{it.label} -> {pred}")
            dst = out_dir / f"annotated_{mode}_{stamp}" / it.person / it.source.replace("/", "_").replace("#", "_")
            dst = dst.with_suffix(".jpg")
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
        fields = ["person", "label", "source", "detected", "reason", "score_personal", "pred_personal",
                  "score_fixed", "pred_fixed", *keys]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(detail)

    def table(method: str, subset: list[dict]) -> dict[str, str]:
        ev = [d for d in subset if d["label"] in ("good", "bad")]
        judged = [d for d in ev if d[f"pred_{method}"]]
        correct = sum(d[f"pred_{method}"] == d["label"] for d in judged)
        bad = [d for d in judged if d["label"] == "bad"]
        good = [d for d in judged if d["label"] == "good"]
        return {
            "인식률": rate(len(judged), len(ev)),
            "정확도": rate(correct, len(judged)),
            "거북목 검출률": rate(sum(d[f"pred_{method}"] == "bad" for d in bad), len(bad)),
            "오알림률": rate(sum(d[f"pred_{method}"] == "bad" for d in good), len(good)),
            "_acc": correct / len(judged) if judged else 0.0,
        }

    lines = [
        f"# 검증 실험 결과 ({'정면' if mode == FRONT else '측면'} 모드)",
        "",
        f"- 실행 시각: {datetime.now():%Y-%m-%d %H:%M}",
        f"- 자료: {root} · 사람 {len(persons)}명 · 분석 프레임 {len(rows)}개",
        f"- 판정 허용 폭: 얼굴 {settings.front_face_tol * 100:.0f}% / 목 {settings.front_neck_tol * 100:.0f}% / "
        f"측면 각도 {settings.side_angle_tol:.0f}° · 민감도 {settings.sensitivity}",
        "",
        "## 전체 결과",
        "",
        "| 방법 | 인식률 | 정확도 | 거북목 검출률 | 오알림률 |",
        "|---|---|---|---|---|",
    ]
    totals = {}
    for method, name in (("personal", "개인 기준 (우리 방식)"), ("fixed", "고정 기준 (모두 같은 기준)")):
        t = table(method, detail)
        totals[method] = t["_acc"]
        lines.append(f"| {name} | {t['인식률']} | {t['정확도']} | {t['거북목 검출률']} | {t['오알림률']} |")
    lines += ["", "## 사람별 결과 (개인 기준)", "", "| 사람 | 인식률 | 정확도 | 거북목 검출률 | 오알림률 |", "|---|---|---|---|---|"]
    for p in persons:
        if p not in personal:
            lines.append(f"| {p} | calib 자료 부족(인식된 사진 3장 미만) | | | |")
            continue
        t = table("personal", [d for d in detail if d["person"] == p])
        lines.append(f"| {p} | {t['인식률']} | {t['정확도']} | {t['거북목 검출률']} | {t['오알림률']} |")

    lines += ["", "## 민감도에 따른 정확도 (개인 기준)", "", "| 민감도 | 정확도 | 거북목 검출률 | 오알림률 |", "|---|---|---|---|"]
    for sens in (0.6, 0.8, 1.0, 1.2, 1.5, 2.0):
        s2 = Settings(**{**settings.__dict__, "sensitivity": sens})
        sub = []
        for r in rows:
            it, f = r["item"], r["features"]
            if it.label == "calib" or not f.ok or it.person not in personal:
                continue
            sc = posture_score(f.values, personal[it.person], mode, s2).value
            sub.append({"label": it.label, "pred_personal": "bad" if sc >= s2.bad_on else "good"})
        t = table("personal", sub)
        lines.append(f"| {sens} | {t['정확도']} | {t['거북목 검출률']} | {t['오알림률']} |")

    acc = totals["personal"]
    verdict = (
        "정면 웹캠만으로 사용 가능 (목표 정확도 80% 이상 달성)" if acc >= 0.8
        else "목표(80%) 미달: 측면 모드를 기본으로 권장하고 정면 모드는 보조로 안내"
    ) if mode == FRONT else ("측면 모드 목표 달성" if acc >= 0.8 else "측면 모드 목표 미달: 카메라 위치·임계값 재조정 필요")
    lines += ["", "## 판정", "", f"**{verdict}** (개인 기준 정확도 {acc * 100:.0f}%)", "",
              f"사진별 상세: `{csv_path.name}`", ""]
    md_path = out_dir / f"eval_{mode}_{stamp}.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return md_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="실험 자료 폴더 (예: data/experiment)")
    parser.add_argument("--mode", choices=MODES, default=FRONT)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--every", type=float, default=0.5, help="영상에서 몇 초마다 한 장씩 뽑을지")
    parser.add_argument("--sensitivity", type=float, default=1.0)
    parser.add_argument("--annotate", action="store_true", help="판정 결과를 그린 사진도 저장")
    args = parser.parse_args()
    evaluate(args.root, args.mode, Settings(sensitivity=args.sensitivity), args.out, args.every, args.annotate)


if __name__ == "__main__":
    main()
