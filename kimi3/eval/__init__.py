"""Evaluation probes."""

from kimi3.eval.needle import (
    NeedleResult,
    build_needle_sample,
    run_extrapolation_probe,
    needle_accuracy,
)
from kimi3.eval.sample_quality import (
    SampleScore,
    english_word_rate,
    proportions_differ,
    python_signature_valid,
    score_reference,
    score_samples,
    wilson_interval,
)

__all__ = [
    "NeedleResult",
    "SampleScore",
    "build_needle_sample",
    "english_word_rate",
    "needle_accuracy",
    "proportions_differ",
    "python_signature_valid",
    "run_extrapolation_probe",
    "score_reference",
    "score_samples",
    "wilson_interval",
]
