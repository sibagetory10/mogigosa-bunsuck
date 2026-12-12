"""개념서 기반 한국사 변형 실제 API 소량 시범 (원문 3개 × 5유형).

시범 원문은 저작권 문제가 없도록 직접 작성한 짧은 개념 요약이다. 저장소(exam_db)는 쓰지 않는다.
실행: python scripts/pilot_history_book.py --env-file <앱의 .streamlit/secrets.toml 경로> --out docs/reports/concept-book-pilot.json
(--env-file은 이름만 남은 인자다. 앱과 같은 키를 쓰려면 secrets.toml을 넘긴다. 키 우선순위는 앱과 같다: 파일 → 환경변수)
비용 상한(--budget-krw, 기본 900원)을 넘으면 남은 작업을 멈춘다.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PILOT_SOURCES: list[dict[str, str]] = [
    {
        "title": "삼국의 정치 발전",
        "text": """삼국의 정치 발전
고구려 소수림왕은 372년에 불교를 받아들이고 태학을 설립하였다.
소수림왕은 373년에 율령을 반포하여 국가 체제를 정비하였다.
고구려 광개토대왕은 신라에 침입한 왜를 물리쳤다.
장수왕은 427년에 평양으로 도읍을 옮기고 남진 정책을 추진하였다.
백제 근초고왕은 마한을 통합하고 고구려의 평양성을 공격하였다.
백제 성왕은 538년에 사비로 도읍을 옮기고 국호를 남부여로 바꾸었다.
신라 법흥왕은 520년에 율령을 반포하고 공복을 제정하였다.
법흥왕은 527년에 이차돈의 순교를 계기로 불교를 공인하였다.
신라 진흥왕은 화랑도를 국가적인 조직으로 개편하였다.
진흥왕은 한강 유역을 차지하고 단양 적성비와 북한산 순수비를 세웠다.
이처럼 삼국은 율령 반포와 불교 수용으로 중앙 집권 체제를 갖추어 갔다.""",
    },
    {
        "title": "조선 초기의 국가 기틀",
        "text": """조선 초기의 국가 기틀 마련
이성계는 1392년에 조선을 건국하였다.
태조는 1394년에 한양으로 도읍을 옮겼다.
정도전은 조선경국전을 지어 통치 체제의 기본 방향을 제시하였다.
태종은 6조 직계제를 실시하여 왕권을 강화하였다.
태종은 1413년에 호패법을 실시하여 인구를 파악하였다.
태종은 사병을 혁파하고 사간원을 독립시켰다.
세종은 집현전을 설치하여 학문 연구를 장려하였다.
세종은 1443년에 훈민정음을 창제하였다.
세종은 4군 6진을 개척하여 북방 영토를 넓혔다.
세종 때에는 측우기와 자격루를 만들어 과학 기술을 발전시켰다.
세조는 직전법을 실시하여 현직 관리에게만 토지를 지급하였다.
세조는 이시애의 난을 진압하고 유향소를 폐지하였다.
성종은 1485년에 경국대전을 완성하여 반포하였다.
성종은 홍문관을 두어 경연을 활성화하였다.""",
    },
    {
        "title": "개항과 근대화 운동",
        "text": """개항과 근대화 운동
흥선 대원군은 비변사를 축소하고 의정부의 기능을 회복하였다.
흥선 대원군은 경복궁을 중건하고 당백전을 발행하였다.
조선은 1876년에 일본과 강화도 조약을 맺어 문호를 개방하였다.
강화도 조약에는 부산 외 2개 항구의 개항과 치외 법권 인정 등이 담겼다.
구식 군인들은 1882년에 차별 대우에 반발하여 임오군란을 일으켰다.
임오군란 이후 청은 조선의 내정에 깊이 간섭하였다.
김옥균 등 급진 개화파는 1884년에 갑신정변을 일으켰다.
갑신정변은 청군의 개입으로 3일 만에 실패하였다.
전봉준이 이끈 동학 농민군은 1894년에 전주성을 점령하였다.
고종은 1897년에 대한 제국을 선포하고 광무개혁을 추진하였다.
독립 협회는 만민 공동회를 열어 자주 국권 운동을 펼쳤다.
갑오개혁으로 과거제가 폐지되고 신분제가 철폐되었다.
이 시기 조선은 서구 열강과도 차례로 조약을 맺었다.""",
    },
]


def _load_key(env_file: str) -> str:
    """앱(src.config.resolve_credentials)과 같은 우선순위: secrets 파일 → 환경변수 GEMINI_API_KEY.

    예전에는 환경변수를 먼저 봐서 셸에 다른(무료 프로젝트) 키가 있으면 앱과 다른 키로 시범을 돌릴 수 있었다.
    어떤 출처의 키를 쓰는지 마지막 4자만 출력한다(키 값은 출력하지 않음).
    """
    from src.config import resolve_script_gemini_key

    try:
        key, source = resolve_script_gemini_key(env_file)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if not key:
        raise SystemExit("GEMINI_API_KEY를 찾지 못했습니다. 앱과 같은 .streamlit/secrets.toml 경로를 넘겨 주세요.")
    print(f"Gemini 키 출처: {source}", file=sys.stderr)
    return key


def _fx(path: str) -> float:
    try:
        return float(json.loads(Path(path).read_text(encoding="utf-8"))["rate"])
    except Exception:  # noqa: BLE001
        from src.config import DEFAULT_USD_TO_KRW

        return float(DEFAULT_USD_TO_KRW)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-file", required=True)
    ap.add_argument("--fx-cache", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-krw", type=float, default=900.0)
    ap.add_argument("--tier", default="flex", choices=["flex", "standard"])
    args = ap.parse_args()

    from src.english_v3.transport import build_v3_client
    from src.gemini.usage import bind_usage_tracker
    from src.history_book_v1.bundle import prepare_book_bundle
    from src.history_book_v1.pipeline import BookGenerationError, generate_book_question, plan_book_job
    from src.history_book_v1.planner import BookPlanError, balanced_answer_slots, feasible_types
    from src.history_book_v1.routing import BOOK_TRANSFORM_TYPES
    from src.history_book_v1.source import build_numbered_source, check_source_size

    rate = _fx(args.fx_cache)
    client = build_v3_client(_load_key(args.env_file), timeout_seconds=90)
    usage: dict[str, Any] = {"usd": 0.0, "calls": 0, "prompt": 0, "output": 0, "cached": 0}
    stage = {"name": "cards"}
    by_stage: dict[str, dict[str, float]] = {}

    def _rec(u: Any) -> None:
        usage["usd"] += u.cost_usd
        usage["calls"] += 1
        usage["prompt"] += u.prompt_tokens
        usage["output"] += u.output_tokens
        usage["cached"] += u.cached_tokens
        s = by_stage.setdefault(stage["name"], {"usd": 0.0, "calls": 0})
        s["usd"] += u.cost_usd
        s["calls"] += 1

    slots = balanced_answer_slots(len(PILOT_SOURCES) * len(BOOK_TRANSFORM_TYPES), random.Random(20261211))
    out: dict[str, Any] = {"fx_rate": rate, "tier": args.tier, "sources": [], "questions": []}
    k = 0
    with bind_usage_tracker(_rec):
        for si, spec in enumerate(PILOT_SOURCES):
            src = build_numbered_source(spec["text"], confirmed=True, title=spec["title"])
            size_errs = check_source_size(src.text)
            stage["name"] = "cards"
            t0 = time.time()
            bundle = prepare_book_bundle(client, src)
            feas = feasible_types(bundle.source, bundle.cards, bundle.excerpts)
            out["sources"].append({
                "title": spec["title"], "chars": len(src.text), "sentences": len(src.sentences), "size_errors": size_errs,
                "cards": len(bundle.cards), "card_warning": bundle.card_warning, "discarded": [f"{cid}: {why}" for cid, why in bundle.discarded], "topic": bundle.topic,
                # 아이템 89: 카드 부족 원인을 다시 볼 수 있게 카드 자체를 남긴다(원문 낱말뿐이라 비밀 없음).
                "card_list": [{k: getattr(c, k) for k in ("card_id", "actor", "name", "predicate_span", "year_text", "sentence_ids")}
                              for c in bundle.cards],
                "excerpts": len(bundle.excerpts), "feasible": {t: ok for t, (ok, _) in feas.items()},
                "infeasible_reasons": {t: why for t, (ok, why) in feas.items() if not ok}, "card_seconds": round(time.time() - t0, 1),
            })
            print(f"[{spec['title']}] 카드 {len(bundle.cards)}개 · 누적 {usage['usd'] * rate:.1f}원", flush=True)
            for t in BOOK_TRANSFORM_TYPES:
                slot = slots[k]
                k += 1
                row: dict[str, Any] = {"source": spec["title"], "type": t, "planned_answer": slot}
                if usage["usd"] * rate > args.budget_krw:
                    row["skipped"] = "budget"
                    out["questions"].append(row)
                    continue
                stage["name"] = "question"
                t0 = time.time()
                try:
                    plan = plan_book_job(bundle, target_type=t, difficulty="수능 한국사 (기본)" if k % 2 else "한능검 심화",
                                         seed=1000 + k, answer_no=slot)
                    res = generate_book_question("", bundle, plan=plan, client=client, use_cache=False, _service_tier=args.tier)
                    row.update({
                        "ok": True, "answer": res.rw.preserved_answer, "difficulty": plan.difficulty, "warning": res.warning,
                        "attempts": res.attempts, "blind_runs": res.blind_runs, "blind_failures": res.blind_failures,
                        "blind_rechecks": res.blind_rechecks, "fallbacks": res.fallbacks, "gate1_rejections": res.gate1_rejections,
                        "gate1_reasons": res.gate1_reasons[:6], "api_retries": res.api_retries,
                        "stem": res.rw.rewritten_stem, "choices": res.rw.rewritten_choices, "explanation": res.rw.pdf_grounded_explanation,
                    })
                except BookPlanError as exc:
                    row.update({"ok": False, "plan_error": str(exc)})
                except BookGenerationError as exc:
                    row.update({"ok": False, "error": str(exc)[:300], "held": exc.held, **{kk: vv for kk, vv in exc.stats.items() if kk != "gate1_reasons"},
                                "gate1_reasons": list(exc.stats.get("gate1_reasons") or [])[:6]})
                except Exception as exc:  # noqa: BLE001
                    row.update({"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
                row["seconds"] = round(time.time() - t0, 1)
                out["questions"].append(row)
                print(f"  - {t}: {'성공' if row.get('ok') else '실패'} · 누적 {usage['usd'] * rate:.1f}원", flush=True)
    out["usage"] = {**usage, "krw": usage["usd"] * rate, "by_stage": {s: {**v, "krw": v["usd"] * rate} for s, v in by_stage.items()}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"총 {usage['calls']}회 호출 · ${usage['usd']:.4f} · {usage['usd'] * rate:.1f}원")


if __name__ == "__main__":
    main()
