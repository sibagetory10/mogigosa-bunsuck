"""한국사 연표 정본(data/korean_history_timeline.json)을 주인 검수용 Markdown 표로 내보낸다.

사용: python scripts/export_history_timeline_review.py [--out docs/korean_history_timeline_review.md] [--check]
--check: 파일이 JSON과 어긋나 있으면 종료 코드 1 (문서 드리프트 검사용).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "korean_history_timeline.json"
DEFAULT_OUT = ROOT / "docs" / "korean_history_timeline_review.md"


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def _date_text(ev: dict) -> str:
    s = ev["start"]
    txt = f"{s['y']}" + (f".{s['m']}" if s.get("m") else "")
    end = ev.get("end")
    if end and end.get("y") != s["y"]:
        txt += f"~{end['y']}"
    return f"{txt} ({ev.get('precision', 'year')})"


def render_review_markdown(doc: dict) -> str:
    eras = {e["code"]: e["name"] for e in doc["eras"]}
    subs = {s["code"]: s["name"] for s in doc["sub_periods"]}
    lines = [
        "# 한국사 연표 정본 검수 목록",
        "",
        "> 이 문서는 `scripts/export_history_timeline_review.py`가 `data/korean_history_timeline.json`에서 자동 생성합니다. 직접 고치지 말고 JSON을 고친 뒤 다시 생성하세요.",
        "",
        f"- 갱신일: {doc.get('updated_at', '')} · 사건 {len(doc['events'])}건 · "
        f"검수 대기(`pending_owner`) {sum(1 for e in doc['events'] if e.get('reviewed_by') == 'pending_owner')}건",
        "- 정밀도: `year`=연 단위만 확정, `month`=월까지 확정. 출처는 해당 백과사전 항목명·교과서 단원 기준입니다.",
        "",
        "## 사건",
        "",
        "| id | 사건명 | 연도(정밀도) | 시대/세부시기 | 출처 |",
        "|---|---|---|---|---|",
    ]
    evs = sorted(doc["events"], key=lambda e: (e["start"]["y"], e["start"].get("m") or 0, e["id"]))
    for ev in evs:
        lines.append(
            f"| `{ev['id']}` | {_cell(ev['name'])} | {_date_text(ev)} | "
            f"{_cell(eras.get(ev['era'], ev['era']))} / {_cell(subs.get(ev['sub_period'], ev['sub_period']))} | "
            f"{_cell('; '.join(ev.get('sources') or []))} |"
        )
    lines += [
        "",
        "## 재위·집권·통치 구간 (재위/집권 시기 유형)",
        "",
        "정답 사건은 구간 경계 연도를 뺀 내부(시작 < 연도 < 끝)만, 오답은 구간에서 3년 이상 떨어진 사건만 씁니다.",
        "",
        "| code | 구간명 | 연도 | 시대 | 발문 |",
        "|---|---|---|---|---|",
    ]
    for rg in doc["regimes"]:
        lines.append(
            f"| `{rg['code']}` | {_cell(rg['name'])} | {rg['start_year']}~{rg['end_year']} | "
            f"{_cell(eras.get(rg['era'], rg['era']))} | {_cell(rg['stem_label'])} |"
        )
    lines += ["", "## 세부 시기", "", "| code | 이름 | 연도 | 시대 |", "|---|---|---|---|"]
    for sp in doc["sub_periods"]:
        lines.append(f"| `{sp['code']}` | {_cell(sp['name'])} | {sp['start_year']}~{sp['end_year']} | {_cell(eras.get(sp['era'], sp['era']))} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    doc = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    md = render_review_markdown(doc)
    out = Path(args.out)
    if args.check:
        current = out.read_text(encoding="utf-8") if out.exists() else ""
        if current != md:
            print(f"{out} 가 연표 JSON과 다릅니다. 스크립트를 다시 실행하세요.", file=sys.stderr)
            return 1
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8", newline="\n")
    print(f"{out} ({len(doc['events'])}건)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
