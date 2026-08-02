"""Gates for the sample-quality scorers.

These exist because the scorers are the thing that closes the P5 gate's second
half. A scorer that is itself wrong would close it falsely, so each one is pinned
against cases whose answer is not a matter of opinion: real Python that must
parse, Python-shaped nonsense that must not, real words against invented ones.
"""

from __future__ import annotations

import pytest

from kimi3.eval.sample_quality import (
    english_word_rate,
    load_word_list,
    proportions_differ,
    python_signature_valid,
    score_reference,
    score_samples,
    wilson_interval,
)

pytestmark = pytest.mark.filterwarnings("ignore")

HAVE_WORDS = bool(load_word_list())


# --- the Python scorer ------------------------------------------------------

def test_a_real_signature_parses():
    assert python_signature_valid("def get_enter_setting_entity_ids(self, set):")


def test_python_shaped_nonsense_does_not_parse():
    """The 200-step failure mode: snake_case texture without grammar."""
    assert not python_signature_valid(
        "def in or the self.get_set_nocate_lasted(self.pats_retateres)"
    )


def test_only_the_first_line_is_judged():
    """A valid signature is not disqualified by whatever follows it."""
    assert python_signature_valid("def f(x):\n    ))) not python at all (((")


def test_a_colon_line_is_completed_before_parsing():
    """``def f(x):`` alone is a SyntaxError; the scorer must supply the body."""
    import ast

    with pytest.raises(SyntaxError):
        ast.parse("def f(x):")
    assert python_signature_valid("def f(x):")


def test_a_non_colon_line_is_parsed_as_written():
    assert python_signature_valid("import os")
    assert not python_signature_valid("import = None")


def test_indentation_is_not_a_syntax_failure():
    """``ast.parse`` raises ``IndentationError`` on any indented line, so without
    dedenting, every method and every function body scores zero on content it got
    right -- including in the corpus reference, which deflates the ceiling."""
    import ast

    with pytest.raises(IndentationError):
        ast.parse("    def method(self, x):\n        pass")
    assert python_signature_valid("    def method(self, x):")
    assert python_signature_valid("        self.value = compute(x)")


def test_scope_is_not_checked_and_that_is_deliberate():
    """A body line has no surrounding function to be judged against.

    ``ast.parse`` obliges: "``return`` outside function" is raised by
    ``compile()``'s symtable pass, not by the parser. Pinned because a switch to
    ``compile`` would silently start failing every generated body line.
    """
    import ast

    ast.parse("return x + 1")                     # parses; compile() would not
    with pytest.raises(SyntaxError):
        compile("return x + 1", "<s>", "exec")

    assert python_signature_valid("    return x + 1")
    assert python_signature_valid("    yield item")
    assert not python_signature_valid("    return = = x")


def test_empty_and_whitespace_score_false():
    assert not python_signature_valid("")
    assert not python_signature_valid("   \n   ")


def test_the_assignment_degenerate_case_is_rejected():
    """``def = None`` was the 400-step output. It is not Python."""
    assert not python_signature_valid("def = None")


# --- the English scorer -----------------------------------------------------

@pytest.mark.skipif(not HAVE_WORDS, reason="no system word list")
def test_real_words_score_high_and_invented_ones_low():
    """Both fixtures are verbatim model output: 400 steps against 200 steps."""
    real, n_real = english_word_rate("import of the domain and for devices")
    fake, n_fake = english_word_rate("nocate retateres pplath serverice transpath")
    assert n_real == 7 and n_fake == 5
    assert real > 0.85
    assert fake == 0.0
    assert real > fake


@pytest.mark.skipif(not HAVE_WORDS, reason="no system word list")
def test_the_word_list_is_permissive_and_the_floor_is_measured_not_assumed():
    """``/usr/share/dict/words`` has 4.6e5 entries including obscure and foreign
    ones (``sordes``, ``rois`` both pass), so a high rate is weaker evidence than
    it looks. What matters is the distance from the floor, and the floor is
    measured here rather than assumed to be zero: uniform random letters score
    0.043 and letter-frequency-matched garbage 0.081, both far under any real
    text. A scorer whose floor drifted up would silently start passing soup.
    """
    import random

    rng = random.Random(0)
    uniform = " ".join(
        "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(3, 9)))
        for _ in range(2000)
    )
    freq = "eeeeeeeeeeeetttttttttaaaaaaaoooooooiiiiiinnnnnnsssssshhhhhrrrrrddddllluuucccmmmfffwwyyppggbbvkjxqz"
    matched = " ".join(
        "".join(rng.choice(freq) for _ in range(rng.randint(3, 9))) for _ in range(2000)
    )
    assert english_word_rate(uniform)[0] < 0.10
    assert english_word_rate(matched)[0] < 0.15
    assert english_word_rate("import of the domain and for devices")[0] > 0.85


@pytest.mark.skipif(not HAVE_WORDS, reason="no system word list")
def test_identifiers_are_split_into_morphemes():
    """snake_case must not be penalised for not being a dictionary entry."""
    rate, n = english_word_rate("get_setting_ids")
    assert n == 3, "underscore-joined identifier should yield three words"
    assert rate > 0.6


@pytest.mark.skipif(not HAVE_WORDS, reason="no system word list")
def test_single_letters_are_not_counted():
    """Otherwise stray characters from broken tokens inflate the rate."""
    _, n = english_word_rate("a b c domain")
    assert n == 1


def test_no_word_list_reports_nan_rather_than_crashing():
    rate, n = english_word_rate("anything", vocab=frozenset())
    assert rate != rate  # NaN
    assert n == 0


# --- aggregation ------------------------------------------------------------

def test_only_code_prompts_are_parsed():
    """Prose completions must not count against the Python rate."""
    s = score_samples({
        "def ": "def f(x):",
        "import ": "import of the domain and for devices as a serverice.",
    })
    assert s.python_total == 1, "the prose prompt should not be parsed as Python"
    assert s.python_valid == 1
    assert s.python_rate == 1.0


def test_english_is_scored_over_every_sample():
    s = score_samples({"def ": "def f(x):", "import ": "import the domain"})
    assert s.english_words >= 3


def test_the_reference_scores_real_corpus_lines():
    lines = [
        "def parse_config(path, strict=True):",
        "    return json.loads(path.read_text())",
        "class Loader(object):",
    ]
    s = score_reference(lines)
    assert s.python_total == 2 and s.python_valid == 2


def test_a_zero_sample_set_does_not_divide_by_zero():
    s = score_samples({})
    assert s.python_rate == 0.0


# --- statistics ---------------------------------------------------------------

def test_wilson_stays_inside_the_unit_interval_where_normal_would_not():
    """The reason Wilson is used at all.

    The normal approximation at 3/72 gives 0.0417 +- 1.96*0.0235 = [-0.005, 0.088]
    -- a negative lower bound on a proportion. Wilson cannot leave [0, 1].
    """
    lo, hi = wilson_interval(3, 72)
    assert 0.0 <= lo <= hi <= 1.0
    assert lo > 0.0, "a rate with successes observed has a positive lower bound"

    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and 0.0 < hi < 0.25, "zero successes still bound the rate"

    lo, hi = wilson_interval(20, 20)
    assert hi == 1.0 and 0.75 < lo < 1.0


def test_the_interval_narrows_as_evidence_grows():
    """Same rate, more samples: the claim gets stronger, not just repeated."""
    narrow = wilson_interval(300, 400)
    wide = wilson_interval(36, 48)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0]) / 2


def test_zero_samples_do_not_divide_by_zero():
    assert wilson_interval(0, 0) == (0.0, 0.0)
    assert proportions_differ((0, 0), (5, 10))["z"] is None


def test_the_measured_trajectory_separates_where_it_should():
    """Pinned against the run in ``docs/RESULTS.md`` so the numbers stay checkable."""
    assert proportions_differ((36, 48), (3, 72))["differ"] is True     # vs soup
    assert proportions_differ((36, 48), (36, 72))["differ"] is True    # vs 1400
    assert proportions_differ((34, 72), (10, 72))["differ"] is True    # 800 vs 300


def test_sample_size_reversed_the_ceiling_verdict():
    """The reason the high-n rescore was run, pinned so the lesson stays attached.

    At 48 generations the 3,000-step checkpoint scored 41/48 = 0.8542, *above* the
    corpus ceiling of 72/88 = 0.8182, and the gap did not separate -- an easy
    result to write up as "reaches corpus-level Python". Re-scoring the same
    checkpoint with 240 generations gave 169/240 = 0.7042 and the model is
    significantly *below* the ceiling. Same weights, five times the evidence,
    opposite conclusion.
    """
    small, large, ceiling = (41, 48), (169, 240), (72, 88)

    weak = proportions_differ(small, ceiling)
    assert weak["differ"] is False and weak["delta"] > 0, "n=48 flattered the model"

    strong = proportions_differ(large, ceiling)
    assert strong["differ"] is True and strong["delta"] < 0, "n=240 reverses it"
    assert strong["z"] < -1.96

    # The two estimates of one checkpoint disagree, which is the warning itself.
    assert proportions_differ(small, large)["differ"] is True

    # Not a device effect: the 48-sample outlier was drawn on CUDA, and a
    # 240-sample CUDA run (168/240) lands on the CPU figure, not on the outlier.
    cuda_high = (168, 240)
    assert proportions_differ(cuda_high, large)["differ"] is False
    assert proportions_differ(cuda_high, small)["differ"] is True

    # 5x the samples buys 1.74x the precision here, not the sqrt(5) = 2.24 a
    # fixed-p intuition suggests: Wilson width also depends on the proportion, and
    # 0.704 sits nearer 0.5 than 0.854 does. Pinned at the measured ratio.
    lo_s, hi_s = wilson_interval(*small)
    lo_l, hi_l = wilson_interval(*large)
    assert 1.7 < (hi_s - lo_s) / (hi_l - lo_l) < 1.8
    assert hi_l < 0.8182, "the high-n upper bound sits under the ceiling"


@pytest.mark.skipif(not HAVE_WORDS, reason="no system word list")
def test_the_english_rate_alone_cannot_separate_soup_from_code():
    """The failure mode that makes the two scorers non-redundant.

    The P5 synthetic arm was trained on procedural filler assembled from a ~40-word
    vocabulary of ordinary English. Every token it emits is a dictionary word, so
    it scores 0.9956 on the English rate -- *higher than real Python source*, which
    is full of identifiers and numerals -- while emitting no valid Python at all
    (0.0417). Pinned here because a high English rate reads like a quality result
    and is not one; only the parser discriminates.
    """
    soup = "def token balances the token. the hybrid router writes the state."
    rate, n = english_word_rate(soup)
    assert n >= 10
    assert rate > 0.95, "grammar-free real words still score near 1.0"
    assert not python_signature_valid(soup)
