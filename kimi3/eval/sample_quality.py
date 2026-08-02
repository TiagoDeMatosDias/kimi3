"""Turn "recognisable Python and English" into a number.

The P5 gate asks for two things: a lower held-out loss, and samples that are
"recognisable Python and English rather than Markov soup".  The first is a
measurement.  The second, as written, is an opinion -- and a gate that closes on
whoever happens to be reading the samples is not a gate.  These scorers make the
second half a measurement too.

Two independent signals, because they fail differently:

``python_signature_valid``
    Hands the first generated line to the CPython parser.  A model that has
    learned Python's *shape* -- snake_case runs, newline-then-indent -- but not
    its grammar fails this; nothing about surface texture gets past ``ast.parse``.

``english_word_rate``
    Fraction of alphabetic runs that appear in the system dictionary.  This is
    what separates ``devices`` from ``serverice``: both are plausibly shaped, only
    one is a word.  Underscore-joined identifiers are split first, so
    ``get_setting_ids`` contributes three real words rather than one non-word.

Neither rewards memorisation.  The parser accepts any grammatical line and the
dictionary accepts any real word, so a model that emits one memorised line scores
well on that sample and is caught by scoring several.  Both are also bounded above
by the corpus itself: ``score_reference`` measures real training text under the
same scorers, which is the only honest ceiling to compare a sample against.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

__all__ = [
    "SampleScore",
    "english_word_rate",
    "load_word_list",
    "proportions_differ",
    "python_signature_valid",
    "score_reference",
    "score_samples",
    "wilson_interval",
]

#: Alphabetic runs of two or more characters.  Single letters are skipped because
#: ``a``/``i`` are real words but so is every stray character in a broken token,
#: which would inflate the rate for exactly the models that deserve it least.
_WORD = re.compile(r"[A-Za-z]{2,}")

DEFAULT_WORD_LIST = Path("/usr/share/dict/words")


@lru_cache(maxsize=4)
def load_word_list(path: str | Path = DEFAULT_WORD_LIST) -> frozenset[str]:
    """Load a newline-separated word list, lowercased.

    Returns an empty set if the list is absent, so callers on a machine without
    ``words`` installed degrade to "cannot score English" rather than crashing.
    """
    p = Path(path)
    if not p.exists():
        return frozenset()
    words = (line.strip().lower() for line in p.read_text(errors="ignore").splitlines())
    return frozenset(w for w in words if w)


def python_signature_valid(text: str) -> bool:
    """Does the first line of ``text`` parse as Python *in some valid context*?

    The gate asks whether the model emits grammatical Python, not whether it
    emits a grammatical *module*, and one difference would otherwise be scored as
    failure: ``ast.parse`` raises ``IndentationError`` on any line with leading
    whitespace, so every method and every function-body line would score zero
    regardless of content.  The line is dedented first.

    That correction applies identically to the model and to the corpus reference,
    so the comparison stays honest.  Without it the *ceiling* collapses too --
    real held-out Python scored 0.31 before the fix -- which flatters the model by
    shrinking the target it is measured against.

    Scope is deliberately not checked.  ``ast.parse("return x")`` succeeds because
    "``return`` outside function" is a ``compile()`` symtable error rather than a
    parse error, which is the behaviour we want: a generated body line has no
    surrounding function to be judged against.

    A trailing colon gets a minimal body, so a real signature is accepted and a
    signature-shaped string is not.  That distinction is the gate.
    """
    stripped = text.split("\n", 1)[0].rstrip().lstrip()
    if not stripped:
        return False
    candidate = f"{stripped}\n    pass" if stripped.endswith(":") else stripped
    try:
        ast.parse(candidate)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return False
    return True


def english_word_rate(text: str, vocab: frozenset[str] | None = None) -> tuple[float, int]:
    """Fraction of alphabetic runs in ``text`` that are dictionary words.

    Underscores and other separators split identifiers first, so this scores the
    morphemes a model actually emits rather than penalising snake_case for not
    being in a dictionary.  Returns ``(rate, n_words)``; the count matters because
    a rate over three words says nothing.
    """
    vocab = load_word_list() if vocab is None else vocab
    if not vocab:
        return (float("nan"), 0)
    words = _WORD.findall(text)
    if not words:
        return (0.0, 0)
    hits = sum(1 for w in words if w.lower() in vocab)
    return (hits / len(words), len(words))


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95 % confidence interval for a proportion, Wilson score method.

    The normal approximation is unusable at the sample sizes here -- a few dozen
    generations -- because it produces intervals that run past 0 or 1 and is badly
    miscalibrated near the ends.  Wilson stays inside the unit interval and holds
    up at small ``n``, which is exactly the regime a generation-quality rate lives
    in.
    """
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def proportions_differ(a: tuple[int, int], b: tuple[int, int], z_crit: float = 1.96) -> dict:
    """Two-proportion z-test on ``(successes, total)`` pairs.

    Reported rather than thresholded, because "not significantly different" at a
    few dozen samples means *underpowered*, not *equal* -- a distinction worth
    keeping visible when the comparison is a model against its own corpus ceiling.
    """
    s1, n1 = a
    s2, n2 = b
    if not n1 or not n2:
        return {"z": None, "differ": None}
    p1, p2 = s1 / n1, s2 / n2
    pooled = (s1 + s2) / (n1 + n2)
    se = (pooled * (1 - pooled) * (1 / n1 + 1 / n2)) ** 0.5
    if se == 0:
        return {"z": 0.0, "differ": False, "delta": 0.0}
    z = (p1 - p2) / se
    return {"z": round(z, 3), "differ": abs(z) > z_crit, "delta": round(p1 - p2, 4)}


@dataclass(frozen=True)
class SampleScore:
    """What a set of generated samples scored, and on how much evidence."""

    python_valid: int
    python_total: int
    english_rate: float
    english_words: int

    @property
    def python_rate(self) -> float:
        return self.python_valid / self.python_total if self.python_total else 0.0

    @property
    def python_ci(self) -> tuple[float, float]:
        return wilson_interval(self.python_valid, self.python_total)

    def as_dict(self) -> dict:
        lo, hi = self.python_ci
        return {
            "python_valid": self.python_valid,
            "python_total": self.python_total,
            "python_rate": round(self.python_rate, 4),
            "python_ci95": [round(lo, 4), round(hi, 4)],
            "english_rate": round(self.english_rate, 4),
            "english_words": self.english_words,
        }


def _score(texts: list[str], code_texts: list[str]) -> SampleScore:
    vocab = load_word_list()
    valid = sum(1 for t in code_texts if python_signature_valid(t))
    joined = "\n".join(texts)
    rate, n = english_word_rate(joined, vocab)
    return SampleScore(valid, len(code_texts), rate, n)


def score_samples(samples: dict[str, str], *, code_prefixes=("def ", "class ")) -> SampleScore:
    """Score a ``{prompt: continuation}`` map as ``extend_training.py`` records it.

    Only continuations from a code prompt are parsed -- asking the Python parser to
    accept a prose completion would measure the prompt, not the model.  English is
    scored over everything, since real Python is full of real words.
    """
    code = [v for k, v in samples.items() if k.startswith(code_prefixes)]
    return _score(list(samples.values()), code)


def score_reference(lines: list[str]) -> SampleScore:
    """Score real corpus text under the same scorers -- the ceiling to compare to.

    Sampled training lines are not perfect Python either (a continuation line is
    not a statement), so the reference is what "recognisable" actually looks like
    on this corpus rather than an assumed 1.0.
    """
    code = [ln for ln in lines if ln.lstrip().startswith(("def ", "class "))]
    return _score(lines, code)
