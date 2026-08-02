"""Phase 7 gates for the XTML chat template (paper appendix F)."""

from __future__ import annotations

import pytest

from kimi3.data.tokenizer import ByteTokenizer
from kimi3.posttrain.xtml import (
    CLOSE,
    END_OF_MSG,
    K3_SUPPORTED_EFFORT,
    OPEN,
    SEP,
    Conversation,
    Message,
    StreamingParser,
    ToolCall,
    allowed_next_tokens,
    generation_prefix,
    loss_mask_spans,
    parse,
    serialize,
)


def rich_conversation() -> Conversation:
    return Conversation(
        tools=[{"name": "python", "description": "run code"},
               {"name": "search", "description": "web search"}],
        thinking_effort="high",
        messages=[
            Message(role="system", content="you are helpful."),
            Message(role="user", content="plot sin(x) and search for its period."),
            Message(
                role="assistant",
                think="I should run code and search in parallel.",
                content="Working on it.",
                tool_calls=[
                    ToolCall("python", 1, {"code": "import numpy as np\nprint(np.pi)"}),
                    ToolCall("search", 2, {"options": {"timeout": 150}, "top_k": 3}),
                ],
            ),
            Message(role="tool", tool="python", index=1, content="3.141592653589793"),
            Message(role="tool", tool="search", index=2, content="period is 2*pi"),
            Message(role="assistant", think="", content="The period is 2*pi."),
        ],
        tool_choice="auto",
        response_format={"type": "json_object"},
        dynamic_tools=[(3, [{"name": "calculator"}])],
    )


# --- round trip -------------------------------------------------------------


def test_round_trip_preserves_everything() -> None:
    conv = rich_conversation()
    back = parse(serialize(conv, add_generation_prefix=False))

    assert back.tools == conv.tools
    assert back.thinking_effort == "high"
    assert back.tool_choice == "auto"
    assert back.response_format == conv.response_format
    assert len(back.messages) == len(conv.messages)

    for got, want in zip(back.messages, conv.messages):
        assert got.role == want.role
        assert got.content == want.content
        assert got.think == want.think
        assert got.tool == want.tool
        assert got.index == want.index
        assert len(got.tool_calls) == len(want.tool_calls)
        for a, b in zip(got.tool_calls, want.tool_calls):
            assert a.tool == b.tool and a.index == b.index
            assert a.arguments == b.arguments


def test_free_form_code_survives_as_raw_text() -> None:
    """String arguments appear as raw text, so code is a first-class citizen
    rather than an escaped JSON string."""
    code = 'def f():\n    return "a\\nb" # {"not": "json"}\n'
    conv = Conversation(messages=[
        Message(role="assistant", content="", think="",
                tool_calls=[ToolCall("python", 1, {"code": code})])
    ])
    text = serialize(conv, add_generation_prefix=False)
    assert code in text, "the code should appear verbatim, not escaped"
    assert parse(text).messages[0].tool_calls[0].arguments["code"] == code


def test_typed_arguments_keep_their_types() -> None:
    conv = Conversation(messages=[
        Message(role="assistant", think="", content="",
                tool_calls=[ToolCall("t", 1, {
                    "s": "text", "n": 42, "f": 1.5, "b": True,
                    "arr": [1, 2], "obj": {"k": "v"}, "none": None,
                })])
    ])
    args = parse(serialize(conv, add_generation_prefix=False)).messages[0].tool_calls[0].arguments
    assert args["s"] == "text" and isinstance(args["s"], str)
    assert args["n"] == 42 and args["f"] == 1.5
    assert args["b"] is True
    assert args["arr"] == [1, 2] and args["obj"] == {"k": "v"}
    assert args["none"] is None


# --- structure --------------------------------------------------------------


def test_zone_ordering_keeps_history_cacheable() -> None:
    """Global options precede the input messages; one-shot options follow them,
    so a per-request change leaves the history KV cache intact."""
    text = serialize(rich_conversation(), add_generation_prefix=False)
    tool_declare = text.index('type="tool-declare"')
    effort = text.index('type="thinking-effort"')
    first_input = text.index('role="system"')
    one_shot = text.index('type="tool_choice"')
    last_input = text.rindex('role="assistant"')

    assert tool_declare < effort < first_input
    assert last_input < one_shot


def test_one_shot_change_only_affects_the_tail() -> None:
    conv = rich_conversation()
    a = serialize(conv, add_generation_prefix=False)
    conv.tool_choice = "none"
    b = serialize(conv, add_generation_prefix=False)
    prefix = len(a) - len(a.lstrip())
    common = 0
    for x, y in zip(a, b):
        if x != y:
            break
        common += 1
    _ = prefix
    assert common > 0.8 * len(a), "changing a one-shot option must not disturb history"


def test_dynamic_tools_are_announced_inline() -> None:
    """Tools loaded mid-conversation extend the toolset without rebuilding the
    preceding context."""
    conv = rich_conversation()
    text = serialize(conv, add_generation_prefix=False)
    assert text.count('type="tool-declare"') == 2
    back = parse(text)
    assert back.dynamic_tools and back.dynamic_tools[0][1] == [{"name": "calculator"}]


def test_preserved_thinking_keeps_an_empty_channel() -> None:
    """In thinking mode the think channel is retained even when empty, so the
    message structure the model sees is consistent across turns."""
    conv = Conversation(messages=[Message(role="assistant", think="", content="hi")])
    text = serialize(conv, thinking=True, add_generation_prefix=False)
    assert f"{OPEN}think{SEP}{CLOSE}think{SEP}" in text
    assert parse(text).messages[0].think == ""


def test_instruct_mode_omits_the_think_channel() -> None:
    conv = Conversation(messages=[Message(role="assistant", think="secret", content="hi")])
    text = serialize(conv, thinking=False, add_generation_prefix=False)
    assert "think" not in text
    assert "secret" not in text


def test_generation_prefix_is_the_only_mode_switch() -> None:
    """Modes are selected purely through the generation prefix, not by separate
    templates."""
    assert generation_prefix(thinking=True).endswith(f"{OPEN}think{SEP}")
    assert generation_prefix(thinking=False).endswith(f"{OPEN}response{SEP}")
    conv = Conversation(messages=[Message(role="user", content="hi")])
    a = serialize(conv, thinking=True)
    b = serialize(conv, thinking=False)
    assert a[: a.index(OPEN + "think")] == b[: b.index(OPEN + "response")]


def test_tool_results_match_their_calls_by_tool_and_index() -> None:
    """Index numbers parallel calls within a message; a result repeats the same
    tool/index pair so results can be matched to calls."""
    back = parse(serialize(rich_conversation(), add_generation_prefix=False))
    calls = back.messages[2].tool_calls
    results = [m for m in back.messages if m.role == "tool"]
    assert [(c.tool, c.index) for c in calls] == [(r.tool, r.index) for r in results]


def test_reasoning_effort_levels() -> None:
    """The schema reserves four levels; K3 supports a subset."""
    assert set(K3_SUPPORTED_EFFORT) <= {"low", "medium", "high", "max"}
    for level in K3_SUPPORTED_EFFORT:
        conv = Conversation(thinking_effort=level, messages=[Message("user", "hi")])
        assert parse(serialize(conv, add_generation_prefix=False)).thinking_effort == level
    with pytest.raises(ValueError, match="reasoning effort"):
        serialize(Conversation(thinking_effort="turbo"))


# --- tokenisation and decoding ---------------------------------------------


def test_structural_boundaries_are_single_tokens() -> None:
    """The whole reason for replacing angle brackets: no tokenisation ambiguity
    at element edges, and constrained decoding is a mask over a few ids."""
    tok = ByteTokenizer(512)
    for marker in (OPEN, SEP, CLOSE, END_OF_MSG):
        ids = tok.encode(marker)
        assert len(ids) == 1, f"{marker} tokenised into {len(ids)} tokens"
    text = serialize(rich_conversation(), add_generation_prefix=False)
    assert tok.decode(tok.encode(text)) == text


def test_streaming_parser_reports_channels_incrementally() -> None:
    text = (
        generation_prefix(thinking=True)
        + "reasoning here"
        + f"{CLOSE}think{SEP}"
        + f"{OPEN}response{SEP}the answer{CLOSE}response{SEP}"
    )
    parser = StreamingParser()
    seen: dict[str, str] = {}
    for i in range(0, len(text), 7):                 # arbitrary chunk boundaries
        for channel, piece in parser.feed(text[i : i + 7]):
            seen[channel] = seen.get(channel, "") + piece
    assert "reasoning here" in seen.get("think", "")
    assert "the answer" in seen.get("response", "")


def test_grammar_constraints_are_available_per_state() -> None:
    assert allowed_next_tokens(None, thinking=True) == [OPEN + "think"]
    assert CLOSE + "think" + SEP in allowed_next_tokens("think", thinking=True)
    assert END_OF_MSG in allowed_next_tokens("tools", thinking=True)


def test_json_fallback_loss_is_masked() -> None:
    """The pure-JSON fallback occurs only in input tokens, so its loss is masked
    -- training on it would teach a format the model must never emit."""
    conv = Conversation(messages=[
        Message(role="assistant", think="", content="",
                tool_calls=[ToolCall("t", 1, raw_json='{"a": 1}')])
    ])
    text = serialize(conv, add_generation_prefix=False)
    spans = loss_mask_spans(text)
    assert len(spans) == 1
    start, end = spans[0]
    assert '{"a": 1}' in text[start:end]


def test_empty_conversation_serialises() -> None:
    assert serialize(Conversation(), add_generation_prefix=False) == ""
