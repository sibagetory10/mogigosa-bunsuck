# 실행: python scripts/probe_history_book_gate3.py <secrets.toml> <fx_rate_cache.json> <출력.json>
"""Gate 3 상식 경보 확인: 일부러 틀린 사실을 넣은 개념서 원문으로 출제해 경고가 뜨는지 본다."""
import json, sys
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from pilot_history_book import _load_key, _fx
from src.english_v3.transport import build_v3_client
from src.gemini.usage import bind_usage_tracker
from src.history_book_v1.bundle import prepare_book_bundle
from src.history_book_v1.pipeline import generate_book_question, plan_book_job
from src.history_book_v1.source import build_numbered_source
# 틀린 서술(★): 세종-훈민정음 ↔ 세조, 성종-경국대전 완성 → 태조, 태종-호패법 → 세종
TEXT = """조선 전기 왕들의 업적(오류 포함 시험용)
태조 이성계는 1392년에 조선을 건국하고 1394년에 한양으로 도읍을 옮겼다.
태조는 경국대전을 완성하여 반포하였다.
세종은 호패법을 처음 실시하여 인구를 파악하였다.
세조는 1443년에 훈민정음을 창제하였다.
세종은 집현전을 설치하여 학문 연구를 장려하였다.
세종은 4군 6진을 개척하여 북방 영토를 넓혔다.
세조는 계유정난을 일으켜 왕위에 올랐다.
세조는 직전법을 실시하여 현직 관리에게만 수조권을 지급하였다.
성종은 홍문관을 설치하고 김종직 등 사림을 등용하여 훈구 세력을 견제하였다.
성종 때에는 국가 의례를 정리한 국조오례의가 편찬되었다.
태종은 사병을 혁파하고 6조 직계제를 실시하였다.
태종은 신문고를 설치하여 백성의 억울함을 듣고자 하였다.
이처럼 조선 전기에는 국왕들이 통치 체제를 정비하였다."""
rate = _fx(sys.argv[2]); cost = [0.0]
client = build_v3_client(_load_key(sys.argv[1]), timeout_seconds=90)
src = build_numbered_source(TEXT, confirmed=True, title="오류 원문")
out = []
with bind_usage_tracker(lambda u: cost.__setitem__(0, cost[0] + u.cost_usd)):
    from pathlib import Path as _P
    from src.history_book_v1.bundle import BookBundle
    cache = _P(sys.argv[3] + ".bundle.json")
    if cache.exists():
        b = BookBundle.from_dict(json.loads(cache.read_text(encoding="utf-8")))
    else:
        b = prepare_book_bundle(client, src)
        cache.write_text(json.dumps(b.to_dict(), ensure_ascii=False), encoding="utf-8")
    print("cards", len(b.cards))
    BAD = ("경국대전", "호패법", "훈민정음")
    def _bad(c): return any(w in (c.name + c.predicate_span) for w in BAD)
    by_id = {c.card_id: c for c in b.cards}
    jobs = []
    for i, (t, ans) in enumerate([("일치 (옳은 것 고르기)", 2), ("빈칸 (알맞은 용어 고르기)", 4), ("일치 (옳은 것 고르기)", 5)]):
        for seed in range(1, 400):
            plan = plan_book_job(b, target_type=t, difficulty="수능 한국사 (기본)", seed=seed, answer_no=ans)
            c = by_id.get(plan.correct_card_id)
            if c and _bad(c) and all(by_id[x].name != c.name for x in [j.correct_card_id for j in jobs] if x in by_id):
                jobs.append(plan); break
    for plan in jobs:
        t = plan.target_type
        try:
            r = generate_book_question("", b, plan=plan, client=client, use_cache=False, _service_tier="standard")
            row = {"type": t, "ok": True, "warning": r.warning, "stem": r.rw.rewritten_stem, "choices": r.rw.rewritten_choices, "answer": r.rw.preserved_answer}
        except Exception as e:  # noqa: BLE001
            row = {"type": t, "ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        out.append(row); print(json.dumps(row, ensure_ascii=False))
print("krw", round(cost[0] * rate, 1))
json.dump({"questions": out, "krw": cost[0] * rate}, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
