"""Pydantic v2 schemas and domain helpers (PEP 562 lazy exports)."""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "src.models.user": (
        "LEGACY_TIER_MAP",
        "TierType",
        "UserRecord",
    ),
    "src.models.payment": (
        "PaymentOrder",
        "PaymentOrderStatus",
        "PaymentPlanType",
        "PaymentSettings",
    ),
    "src.models.vocab": (
        "EnglishDictEntry",
        "EnglishDictSense",
        "UserVocabItem",
        "normalize_english_dict_key",
    ),
    "src.models.question": (
        "BatchFilePairingOutput",
        "BatchQuestionTagItem",
        "ENGLISH_DEFAULT_EXCLUDED_Q_NUMS",
        "ENGLISH_SHARED_PASSAGE_SETS",
        "ENGLISH_TRANSFORM_TYPES",
        "ExamHeaderMetadata",
        "MixedPdfClassificationOutput",
        "MixedPdfRoleItem",
        "ProblemAnswerPairItem",
        "QuestionExtractionOutput",
        "QuestionRecord",
        "SlimBatchExamExtractionOutput",
        "SlimBatchQuestionTagItem",
        "SlimQuestionExtractionOutput",
        "SubjectCategory",
        "_coerce_grade_int",
        "infer_subject_category",
        "normalize_english_group_id",
        "normalize_exam_title_year",
        "normalize_exam_year",
        "normalize_korean_group_id",
        "populate_question_exam_metadata",
    ),
    "src.models.concept": (
        "AutoConceptPageDetectionOutput",
        "AutoConceptRangeItem",
        "BatchMatchResult",
        "ConceptBookCoverMetadata",
        "ConceptBookExtractionOutput",
        "ConceptBookRecord",
        "ConceptUnit",
        "ConceptWhitelist",
        "QuestionMatchJudgment",
        "RewrittenQuestion",
        "RewrittenQuestionBlindVerdict",
        "TocExtractionOutput",
        "TocUnitItem",
        "build_whitelist_from_concept_units",
        "resolve_question_concept_reference",
    ),
    "src.models.study_material": (
        "MaterialSourceKind",
        "StudyMaterialBlindVerdict",
        "StudyMaterialEmbeddedQuestion",
        "StudyMaterialExtractionOutput",
        "StudyMaterialHeaderMetadata",
        "StudyMaterialPassageItem",
        "StudyMaterialRecord",
        "StudyMaterialVariantDraft",
        "build_whitelist_from_study_materials",
        "find_related_exam_passages_for_material",
    ),
    "src.models.elective_dedup": (
        "build_track_exam_name",
        "dedup_common_exam_records",
        "dedup_common_korean_sets",
        "extract_base_exam_identity_for_dedup",
        "extract_exam_track_from_name",
        "is_common_elective_question",
        "strip_track_suffix_from_exam_name",
    ),
    "src.models.korean": (
        "BatchKoreanTextOutput",
        "BatchKoreanVisionOutput",
        "KoreanBlindQuestionVerdict",
        "KoreanBlindSetVerdict",
        "KoreanCharacterEdge",
        "KoreanDiagramNode",
        "KoreanEmotionPoint",
        "KoreanGraphCurve",
        "KoreanGraphSpec",
        "KoreanMarkerVocabItem",
        "KoreanMatrixRow",
        "KoreanParagraphSummary",
        "KoreanPassageAnalysisOutput",
        "KoreanPoetryLineNote",
        "KoreanPoetryMarginBracket",
        "KoreanPoetryMark",
        "KoreanPoetryWorkAnnotation",
        "KoreanQuestionExtractionItem",
        "KoreanSetQuestionOutput",
        "KoreanSetReconstructionOutput",
        "KoreanSetRepairOutput",
        "KoreanSingleExtractionOutput",
        "KoreanVisualDiagram",
        "SlimKoreanTextItem",
        "SlimKoreanVisionItem",
    ),
    "src.models.english": (
        "BatchEnglishDeltaOutput",
        "BatchEnglishVisionOutput",
        "CURRENT_ENGLISH_ANALYSIS_VERSION",
        "EnglishPassageAnalysisOutput",
        "EnglishPassageSummaryDiagramOutput",
        "EnglishQuestionExtractionItem",
        "EnglishSentenceAnalysisItem",
        "EnglishSingleExtractionOutput",
        "SlimEnglishDeltaItem",
        "SlimEnglishVisionItem",
    ),
    "src.models.tagging_audit": (
        "AiAuditVerdict",
        "AiBatchAuditOutput",
        "AiQuestionAuditRecord",
        "AiSingleAuditOutput",
        "AuditDismissal",
        "AuditHistoryEntry",
        "AuditIssue",
        "AuditScope",
        "AuditSeverity",
        "AuditSource",
        "AutoFixResult",
        "ExamL1Summary",
        "L1AuditReport",
        "L1ExamHealthRow",
        "PatchApplyResult",
        "TaggingAuditState",
        "is_legacy_exam_l1_summary_key",
        "make_exam_l1_summary_key",
        "parse_exam_l1_summary_key",
    ),
}

_SYMBOL_TO_MODULE: dict[str, str] = {
    sym: mod for mod, syms in _SUBMODULE_EXPORTS.items() for sym in syms
}

__all__ = sorted(_SYMBOL_TO_MODULE.keys())


def __getattr__(name: str) -> Any:
    mod_name = _SYMBOL_TO_MODULE.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name)
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
