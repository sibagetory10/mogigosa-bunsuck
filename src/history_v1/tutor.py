"""한국사 변형 문항 AI 해설·1:1 추가 질문 (연표 근거 해설을 정답 근거로 고정)."""

from __future__ import annotations

from google.genai import types

from src.config import FLASH_LITE_MODEL, resolve_routed_model_name
from src.english_v3.transport import build_v3_client
from src.gemini.usage import _emit_usage_from_response
from src.models.concept import RewrittenQuestion
from src.text_formatter.general import CIRCLED_NUMS

_GUARD = (
    "아래 [연표 근거]의 연도와 정답은 검증된 연표 데이터이므로 절대 바꾸거나 반박하지 마세요. "
    "연표 근거에 없는 새 연도는 쓰지 말고, 고등학교 한국사 교과서 공통 내용만 사용하세요."
)

# 개념서 기반 문항(해설이 '[원문 근거]'로 시작)은 정답이 학생이 넣은 개념서 원문 기준이다.
_BOOK_GUARD = (
    "아래 [원문 근거]는 학생이 공부한 개념서 문장이며, 정답은 이 원문을 기준으로 검증되었습니다. "
    "정답을 바꾸거나 반박하지 말고, 원문 근거에 없는 새 사실·연도는 쓰지 마세요."
)


def _is_book_question(rw: RewrittenQuestion) -> bool:
    return "[원문 근거]" in (rw.pdf_grounded_explanation or "")


def _guard_for(rw: RewrittenQuestion) -> str:
    return _BOOK_GUARD if _is_book_question(rw) else _GUARD


def _question_block(rw: RewrittenQuestion) -> str:
    choices = "\n".join(f"{CIRCLED_NUMS[i]} {c}" for i, c in enumerate(rw.rewritten_choices[:5]))
    return (
        f"[문항]\n{rw.rewritten_stem}\n\n[선지]\n{choices}\n\n"
        f"[정답·연표 근거]\n{rw.pdf_grounded_explanation}"
    )


def _generate_text(api_key: str, prompt: str, temperature: float) -> str:
    client = build_v3_client(api_key)
    eff_model = resolve_routed_model_name(FLASH_LITE_MODEL)
    resp = client.models.generate_content(
        model=eff_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=temperature,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL, include_thoughts=False),
        ),
    )
    _emit_usage_from_response(resp, eff_model, service_tier="standard")
    return (getattr(resp, "text", "") or "").strip()


def generate_history_explanation(api_key: str, rw: RewrittenQuestion, user_answer: str = "") -> str:
    """자료 판별 → 연대 근거 → 선지별 정오 분석 순서의 한국어 해설을 만든다."""
    prompt = (
        "다음 한국사 변형 문항의 해설을 학생 눈높이로 작성하세요.\n"
        f"{_guard_for(rw)}\n"
        + (
            "구성: 1. **문항 요지** 2. **원문 근거** 3. **①~⑤ 선지 분석** 4. **함께 알아 둘 개념**\n"
            if _is_book_question(rw)
            else "구성: 1. **자료 판별** (자료가 가리키는 사건·시기와 핵심 단서) 2. **연대 근거** 3. **①~⑤ 선지 분석** 4. **함께 알아 둘 개념**\n"
        )
        + (f"(학생 제출 답: {user_answer}번. 오답이면 왜 틀렸는지 1줄 짚어 주세요.)\n" if user_answer else "")
        + "\n"
        + _question_block(rw)
    )
    return _generate_text(api_key, prompt, 0.25) or "해설을 생성하지 못했습니다."


def chat_followup_with_history(
    api_key: str,
    rw: RewrittenQuestion,
    chat_history: list[dict[str, str]],
    user_query: str,
) -> str:
    """문항·연표 근거만을 바탕으로 학생 질문에 답한다."""
    history_txt = "\n".join(
        f"{'학생' if m.get('role') == 'user' else '선생님'}: {m.get('content', '')}" for m in (chat_history or [])[-6:]
    )
    prompt = (
        "당신은 고등학교 한국사 선생님입니다. 아래 문항을 근거로 학생 질문에 친절하고 정확하게 답하세요.\n"
        f"{_guard_for(rw)}\n\n{_question_block(rw)}\n"
        + (f"\n[이전 대화]\n{history_txt}\n" if history_txt else "")
        + f"\n[학생 질문]: {user_query}"
    )
    return _generate_text(api_key, prompt, 0.3) or "답변을 생성하지 못했습니다."
