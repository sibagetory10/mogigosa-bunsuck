from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

FLASH_LITE_MODEL: str = "gemini-3.5-flash-lite"
FLASH_LITE_LABEL: str = "Gemini 3.5 Flash-Lite"
FLASH_3_6_MODEL: str = "gemini-3.6-flash"
FLASH_3_8_MODEL: str = "gemini-3.8-flash"

MODEL_LABELS: dict[str, str] = {
    FLASH_LITE_MODEL: FLASH_LITE_LABEL,
    FLASH_3_6_MODEL: "Gemini 3.6 Flash",
    FLASH_3_8_MODEL: "Gemini 3.8 Flash",
}
DEFAULT_MODEL: str = FLASH_LITE_MODEL
EXAM_TAGGING_MODEL: str = FLASH_LITE_MODEL
EXAM_NO_ANSWER_SOLVER_MODEL: str = FLASH_LITE_MODEL
CONCEPT_DB_BUILD_MODEL: str = FLASH_LITE_MODEL
CONCEPT_SCOPE_MODEL: str = FLASH_LITE_MODEL

# 2단계 AI NCIC 성취기준 보정 가드·상한
ENABLE_STAGE2_NCIC_REFINEMENT: bool = True
MAX_STAGE2_NCIC_CALLS_PER_EXAM: int = 2
MAX_STAGE2_NCIC_QUESTIONS_PER_CALL: int = 15

# Gemini 3.5 Flash-Lite 공식 API 단가 (USD / 1M tokens, 출력 단가는 사고 토큰 포함)
FLASH_LITE_INPUT_USD_PER_1M: float = 0.30
FLASH_LITE_CACHED_INPUT_USD_PER_1M: float = 0.03
FLASH_LITE_OUTPUT_USD_PER_1M: float = 2.50
MODEL_TOKEN_PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    FLASH_LITE_MODEL: {
        "input": FLASH_LITE_INPUT_USD_PER_1M,
        "cached_input": FLASH_LITE_CACHED_INPUT_USD_PER_1M,
        "output": FLASH_LITE_OUTPUT_USD_PER_1M,
    },
    FLASH_3_6_MODEL: {
        "input": 0.75,
        "cached_input": 0.075,
        "output": 3.75,
    },
    FLASH_3_8_MODEL: {
        "input": 0.75,
        "cached_input": 0.075,
        "output": 3.75,
    },
}
DEFAULT_USD_TO_KRW: float = 1335.0

ROUTABLE_ENGLISH_MODELS: frozenset[str] = frozenset({
    FLASH_LITE_MODEL,
    FLASH_3_6_MODEL,
    FLASH_3_8_MODEL,
})


def resolve_api_model_name(model_choice: str | None) -> str:
    """모든 모델 요청을 단일 모델(gemini-3.5-flash-lite)로 정규화한다."""
    _ = model_choice
    return FLASH_LITE_MODEL


def resolve_routed_model_name(model_choice: str | None, allow_flash_escalation: bool = False) -> str:
    """영어 v3 라우터용 모델 정규화 (허용 플래그가 켜진 경우에만 Flash 3.6/3.8 라우팅 허용)."""
    cand = (model_choice or "").strip()
    if allow_flash_escalation and cand in ROUTABLE_ENGLISH_MODELS:
        return cand
    return FLASH_LITE_MODEL


def resolve_usd_to_krw_rate() -> float:
    """st.secrets('USD_TO_KRW') -> 환경변수 -> 기본값(1335.0) 순으로 USD->KRW 환율을 로드한다."""
    raw = _safe_get_secret(["USD_TO_KRW", "usd_to_krw"])
    if raw is None:
        raw = os.environ.get("USD_TO_KRW", "").strip() or None
    if raw is not None:
        try:
            val = float(str(raw).replace(",", "").strip())
            if 500.0 <= val <= 5000.0:
                return val
        except (ValueError, TypeError):
            pass
    return DEFAULT_USD_TO_KRW


def resolve_billing_api_key() -> str:
    """선택 사항인 Google Cloud Billing Catalog API 키(st.secrets 또는 환경변수)를 로드한다."""
    sec_val = _safe_get_secret(
        ["GOOGLE_BILLING_API_KEY", "CLOUD_BILLING_API_KEY", "google_billing_api_key"]
    )
    if isinstance(sec_val, str) and sec_val.strip():
        return sec_val.strip()
    for env_k in ("GOOGLE_BILLING_API_KEY", "CLOUD_BILLING_API_KEY"):
        v = os.environ.get(env_k, "").strip()
        if v:
            return v
    return ""


@dataclass
class ResolvedCredentials:
    gemini_api_key: str
    gemini_source: str


@dataclass
class AdminConfig:
    admin_usernames: set[str]
    admin_password: str
    source: str


def _safe_get_secret(candidate_keys: list[str]):
    """st.secrets가 없거나 키가 없는 환경에서도 예외 없이 값을 조회한다."""
    try:
        import streamlit as st

        secrets_obj = st.secrets
        for key in candidate_keys:
            if key in secrets_obj:
                return secrets_obj[key]
    except Exception:
        return None
    return None


def resolve_credentials(
    manual_gemini_key: str = "",
) -> ResolvedCredentials:
    """st.secrets -> 환경변수 -> 사이드바 수동 입력 우선순위로 Gemini API 인증 정보를 로드한다."""
    gemini_key = ""
    gemini_source = "미설정"
    sec_gemini = _safe_get_secret(list(GEMINI_SECRET_KEY_NAMES))
    if isinstance(sec_gemini, str) and sec_gemini.strip():
        gemini_key = sec_gemini.strip()
        gemini_source = "st.secrets"
    elif os.environ.get("GEMINI_API_KEY", "").strip():
        gemini_key = os.environ["GEMINI_API_KEY"].strip()
        gemini_source = "환경변수"
    elif manual_gemini_key.strip():
        gemini_key = manual_gemini_key.strip()
        gemini_source = "사이드바 수동 입력"

    return ResolvedCredentials(
        gemini_api_key=gemini_key,
        gemini_source=gemini_source,
    )


GEMINI_SECRET_KEY_NAMES: tuple[str, ...] = ("GEMINI_API_KEY", "gemini_api_key")


def mask_api_key(key: str) -> str:
    """로그용: 키 값은 절대 쓰지 않고 마지막 4자만 보인다."""
    k = (key or "").strip()
    return f"…{k[-4:]}" if len(k) >= 8 else ("(없음)" if not k else "…(짧은 값)")


def resolve_script_gemini_key(secrets_path: str | os.PathLike[str] | None) -> tuple[str, str]:
    """스크립트(시범·프로브)용 Gemini 키. 앱(resolve_credentials)과 같은 출처·우선순위를 쓴다.

    1) secrets 파일(.streamlit/secrets.toml 형식)의 GEMINI_API_KEY → gemini_api_key  (앱의 st.secrets)
    2) 환경변수 GEMINI_API_KEY  (앱과 같이 secrets 다음)
    예전 스크립트는 환경변수를 먼저 봐서, 셸에 다른 프로젝트 키가 있으면 앱과 다른 키로 호출할 수 있었다.
    .env 파일을 주면 같은 우선순위로 그 파일의 GEMINI_API_KEY 줄을 읽되, 앱은 .env를 읽지 않는다는 출처 표시를 남긴다.
    반환: (키, 출처 설명). 출처 설명에는 키 값 대신 마지막 4자만 넣는다. 못 찾으면 ("", "미설정").
    경로를 줬는데 파일이 없으면 stderr에 경고를 남기고 환경변수로 넘어간다. TOML 문법 오류는 ValueError(내용 없이 위치만).
    .env에서는 'export GEMINI_API_KEY=…' 줄도 읽는다. 키 값은 어디에도 출력하지 않는다.
    """
    path = Path(secrets_path) if secrets_path else None
    if path is not None and not path.is_file():
        import sys

        print(f"경고: Gemini 키 파일이 없습니다: {path} — 환경변수 GEMINI_API_KEY를 찾습니다.", file=sys.stderr)
    if path is not None and path.is_file():
        key = ""
        if path.suffix.lower() == ".toml":
            import tomllib

            try:
                data = tomllib.loads(path.read_text(encoding="utf-8"))
            except tomllib.TOMLDecodeError as exc:
                # 오류 문구에는 줄·칸 위치만 있다(값은 넣지 않음).
                raise ValueError(f"secrets 파일을 TOML로 읽지 못했습니다: {path} ({exc})") from None
            found = ""
            for name in GEMINI_SECRET_KEY_NAMES:
                v = data.get(name)
                if isinstance(v, str) and v.strip():
                    key, found = v.strip(), name
                    break
            label = f"secrets 파일 {path} [{found}]"
        else:
            for line in path.read_text(encoding="utf-8").splitlines():
                name, sep, val = line.partition("=")
                name = re.sub(r"^\s*export\s+", "", name)
                if sep and name.strip() in GEMINI_SECRET_KEY_NAMES:
                    key = val.split(" #", 1)[0].strip().strip('"').strip("'")
                    if key:
                        break
            label = f".env 파일 {path} (앱은 이 파일을 읽지 않음)"
        if key:
            return key, f"{label} {mask_api_key(key)}"
    env = os.environ.get("GEMINI_API_KEY", "").strip()
    if env:
        return env, f"환경변수 GEMINI_API_KEY {mask_api_key(env)}"
    return "", "미설정"


DEFAULT_ADMIN_USERNAMES: set[str] = {"sibagetory10"}


def resolve_admin_config() -> AdminConfig:
    """st.secrets -> 환경변수 순서로 관리자 아이디 목록 및 관리자 비밀번호를 로드한다."""
    raw_users = _safe_get_secret(["ADMIN_USERNAMES", "ADMIN_USERNAME", "admin_usernames", "admin_username"])
    source = "기본 설정"
    usernames: set[str] = set(DEFAULT_ADMIN_USERNAMES)

    if raw_users is not None:
        source = "st.secrets"
    else:
        env_users = os.environ.get("ADMIN_USERNAMES") or os.environ.get("ADMIN_USERNAME") or ""
        if env_users.strip():
            raw_users = env_users
            source = "환경변수"

    if isinstance(raw_users, str):
        usernames |= {u.strip().lower() for u in raw_users.split(",") if u.strip()}
    elif isinstance(raw_users, (list, tuple, set)):
        usernames |= {str(u).strip().lower() for u in raw_users if str(u).strip()}

    admin_pw = ""
    sec_pw = _safe_get_secret(["ADMIN_PASSWORD", "admin_password"])
    if isinstance(sec_pw, str) and sec_pw.strip():
        admin_pw = sec_pw.strip()
        source = "st.secrets"
    elif os.environ.get("ADMIN_PASSWORD", "").strip():
        admin_pw = os.environ["ADMIN_PASSWORD"].strip()
        if source == "기본 설정":
            source = "환경변수"

    return AdminConfig(
        admin_usernames=usernames,
        admin_password=admin_pw,
        source=source,
    )


@dataclass
class GoogleLoginConfig:
    """사용자 웹 로그인용 Google OAuth 2.0 클라이언트 설정."""

    client_id: str
    client_secret: str
    redirect_uri: str
    source: str

    @property
    def is_configured(self) -> bool:
        return bool(self.client_id and self.client_secret and self.redirect_uri)


def resolve_google_login_config() -> GoogleLoginConfig:
    """st.secrets -> 환경변수 순서로 웹 로그인용 Google OAuth 2.0 설정을 로드한다.

    Drive용 GOOGLE_OAUTH(Desktop 앱 토큰)와는 별도로 관리한다.
    """
    sec_section = _safe_get_secret(["google_login", "GOOGLE_LOGIN"])
    section_map = sec_section if isinstance(sec_section, Mapping) else {}

    def _pick(sec_keys: list[str], env_key: str, section_key: str) -> tuple[str, str]:
        raw_sec = _safe_get_secret(sec_keys)
        if isinstance(raw_sec, str) and raw_sec.strip():
            return raw_sec.strip(), "st.secrets"
        sec_inner = section_map.get(section_key) or section_map.get(section_key.upper())
        if isinstance(sec_inner, str) and sec_inner.strip():
            return sec_inner.strip(), "st.secrets"
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            return env_val, "환경변수"
        return "", ""

    client_id, src_id = _pick(
        ["GOOGLE_LOGIN_CLIENT_ID", "google_login_client_id"],
        "GOOGLE_LOGIN_CLIENT_ID",
        "client_id",
    )
    client_secret, src_sec = _pick(
        ["GOOGLE_LOGIN_CLIENT_SECRET", "google_login_client_secret"],
        "GOOGLE_LOGIN_CLIENT_SECRET",
        "client_secret",
    )
    redirect_uri, src_uri = _pick(
        ["GOOGLE_LOGIN_REDIRECT_URI", "google_login_redirect_uri"],
        "GOOGLE_LOGIN_REDIRECT_URI",
        "redirect_uri",
    )

    source = next((s for s in (src_id, src_sec, src_uri) if s), "미설정")
    return GoogleLoginConfig(
        client_id=client_id,
        client_secret=client_secret,
        redirect_uri=redirect_uri,
        source=source,
    )
