#!/usr/bin/env python3
"""Serve the trained model over an OpenAI-compatible HTTP API.

LM Studio / llama.cpp can't host this architecture (custom KDA / Gated MLA /
Stable LatentMoE), but nothing stops the model from speaking OpenAI's protocol
itself.  This script loads a checkpoint with the same code the demos use and
exposes:

    GET  /                     a small browser test bench (scripts/ui.html)
    GET  /v1/models
    POST /v1/chat/completions
    POST /v1/completions
    POST /v1/responses      (OpenAI's newer Responses API, incl. streaming)

so any OpenAI-compatible client (OpenAI SDK, agent frameworks, Pi-agent, ...)
can point its ``base_url`` here instead of at a provider.

Honest caveat: there is no chat template and no instruction tuning, so the model
*continues* your text -- it extends the last message rather than answering it,
exactly like ``demos/1_complete.py``.  It's a text-completion backend wearing a
chat API costume, which is what a raw pretrained backbone can actually do.

Pure stdlib apart from torch and the kimi3 package: no FastAPI, no uvicorn.

    python scripts/serve_openai.py --config configs/shade.yaml \
        --checkpoint runs/shade/shade.pt --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kimi3.config import load_config  # noqa: E402
from kimi3.data.tokenizer import build_tokenizer  # noqa: E402
from kimi3.model import Kimi3ForCausalLM  # noqa: E402

#: Control-token ids that terminate a response: <pad>, <eos>, [end_of_msg].
_STOP_IDS = {256, 258, 262}
#: Structural markers the tokenizer renders as literal text when generated;
#: stripped from the tail of output so responses don't end in XTML noise.
_XTML = ("[open]", "[sep]", "[close]", "[end_of_msg]")
_DEFAULT_MAX_TOKENS = 128


# --------------------------------------------------------------------------- #
# model loading / generation
# --------------------------------------------------------------------------- #

def load(config_path: Path, checkpoint: Path, device: str):
    """Return ``(model, tokenizer)`` for a trained checkpoint."""
    cfg = load_config(config_path)
    model = Kimi3ForCausalLM(cfg).to(device)
    blob = torch.load(checkpoint, map_location=device, weights_only=False)
    state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    model.load_state_dict(state)
    model.eval()
    tok = build_tokenizer(cfg.train.data, cfg.model.vocab_size)
    return model, tok


def _top_p_filter(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
    cum = sorted_probs.cumsum(dim=-1)
    keep = cum - sorted_probs < top_p
    keep[..., 0] = True
    filtered = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs * keep)
    return filtered / filtered.sum(-1, keepdim=True).clamp_min(1e-9)


def _strip_trailing_markers(text: str) -> str:
    for marker in _XTML:
        if text.endswith(marker):
            return text[: -len(marker)]
    return text


def _generate(model, tok, prompt_ids, *, max_new_tokens, temperature, top_p):
    """Yield ``(delta, sampled, stopped)`` for each token as it's generated.

    Sampling loop mirrors ``Kimi3ForCausalLM.generate`` but streams.  Deltas are
    the *new* decoded text since the previous step; a partial trailing UTF-8 byte
    (decode renders it as U+FFFD) is held back until the character resolves.
    """
    caches = model.init_caches(
        1, device=prompt_ids.device, dtype=next(model.parameters()).dtype
    )
    tokens = prompt_ids
    with torch.inference_mode():
        out = model(tokens, caches=caches)
    prev_text = tok.decode(tokens[0].tolist())
    sampled = 0
    stopped = False
    for _ in range(max_new_tokens):
        with torch.inference_mode():
            logits = out.logits[:, -1].float()
            if temperature <= 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                if top_p < 1.0:
                    probs = _top_p_filter(probs, top_p)
                nxt = torch.multinomial(probs, 1)
        tokens = torch.cat([tokens, nxt], dim=1)
        sampled += 1
        stopped = int(nxt.item()) in _STOP_IDS
        with torch.inference_mode():
            out = model(nxt, caches=caches)
        full = tok.decode(tokens[0].tolist())
        if full.endswith("�") and not stopped:
            continue  # byte stream is mid-UTF8-char; emit once it resolves
        delta = _strip_trailing_markers(full[len(prev_text):])
        if delta:
            yield delta, sampled, stopped
        prev_text = full
        if stopped:
            break
    # Flush whatever a max_tokens cut-off deferred mid-character.
    full = tok.decode(tokens[0].tolist())
    tail = _strip_trailing_markers(full[len(prev_text):])
    if tail:
        yield tail, sampled, stopped


def generate(model, tok, prompt: str, *, max_new_tokens, temperature, top_p):
    """Continue ``prompt``; return ``(text, completion_tokens, stopped)``."""
    ids = torch.tensor(
        [tok.encode(prompt)], dtype=torch.long, device=next(model.parameters()).device
    )
    text = ""
    n = 0
    stopped = False
    for delta, sampled, stopped in _generate(
        model, tok, ids,
        max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
    ):
        text += delta
        n = sampled
    return text, n, stopped, len(ids[0])


# --------------------------------------------------------------------------- #
# OpenAI-compatible HTTP layer
# --------------------------------------------------------------------------- #

class Handler(BaseHTTPRequestHandler):
    model = None
    tokenizer = None
    model_id = "kimi3"
    #: HTML for the test bench at ``GET /`` (scripts/ui.html), None if absent.
    ui_page = None

    def log_message(self, fmt, *args):  # quiet, one line per request
        sys.stderr.write("[http] " + fmt % args + "\n")

    def _send(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str, code: str = "invalid_request_error") -> None:
        self._send(status, {"error": {"message": message, "type": code, "code": code}})

    def _send_html(self, status: int, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        return json.loads(raw.decode("utf-8")) if raw else {}

    # -- params -------------------------------------------------------------

    def _params(self, body: dict) -> tuple[dict, bool]:
        """Generation kwargs + whether the client asked for streaming."""
        if "n" in body and int(body.get("n", 1)) != 1:
            raise ValueError("only n=1 is supported")
        params = {
            "max_new_tokens": max(1, min(int(body.get("max_tokens", _DEFAULT_MAX_TOKENS)), 2048)),
            "temperature": max(0.0, float(body.get("temperature", 0.7))),
            "top_p": min(1.0, max(0.0, float(body.get("top_p", 0.9)))),
        }
        return params, bool(body.get("stream", False))

    def _prompt_from(self, body: dict) -> str:
        messages = body.get("messages")
        for msg in reversed(messages or []):
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return content
            if isinstance(content, list):
                text = "".join(
                    p.get("text", "") for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                ).strip()
                if text:
                    return text
        raise ValueError("no user/assistant text message to continue")

    def _encode(self, prompt: str):
        return torch.tensor(
            [Handler.tokenizer.encode(prompt)], dtype=torch.long,
            device=next(Handler.model.parameters()).device,
        )

    def _responses_prompt(self, body: dict) -> str:
        """The last text from the Responses API ``input`` (string or item list)."""
        inp = body.get("input")
        if isinstance(inp, str):
            if inp.strip():
                return inp
            raise ValueError("empty input")
        if isinstance(inp, list):
            for item in reversed(inp):
                text = self._item_text(item)
                if text:
                    return text
        raise ValueError("no text input to continue")

    def _item_text(self, item) -> str:
        if isinstance(item, str):
            return item.strip()
        if not isinstance(item, dict):
            return ""
        content = item.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            return "".join(
                p.get("text", "") or p.get("input_text", "") for p in content
                if isinstance(p, dict)
            ).strip()
        text = item.get("text") or item.get("input_text")  # bare input_text item
        return text.strip() if isinstance(text, str) else ""

    # -- streaming ----------------------------------------------------------

    def _stream(self, chunks):
        """Write SSE frames for ``(event, payload)`` pairs, then ``[DONE]``.

        ``event`` is None for the chat/completions endpoints (which use bare
        ``data:`` frames) and an SSE event name for the Responses API.
        """
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        try:
            for event, payload in chunks:
                data = json.dumps(payload, ensure_ascii=False)
                frame = f"event: {event}\n" if event else ""
                self.wfile.write((frame + "data: " + data + "\n\n").encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # client went away mid-stream

    # -- endpoints ----------------------------------------------------------

    def do_GET(self):
        if self.path == "/v1/models":
            self._send(200, {
                "object": "list",
                "data": [{"id": Handler.model_id, "object": "model",
                          "created": 0, "owned_by": "kimi3"}],
            })
        elif self.path == "/":
            if Handler.ui_page is not None:
                self._send_html(200, Handler.ui_page)
            else:
                self._send(200, {
                    "id": Handler.model_id,
                    "status": "ok",
                    "endpoints": ["/v1/models", "/v1/completions",
                                  "/v1/chat/completions", "/v1/responses"],
                    "note": "raw continuation model -- responses extend the prompt, "
                            "they do not answer it",
                })
        else:
            self._error(404, f"unknown path: {self.path}", "not_found")

    def do_POST(self):
        try:
            body = self._read_body()
        except Exception as exc:
            return self._error(400, f"bad request body: {exc}")
        if self.path == "/v1/completions":
            return self._handle_completions(body)
        if self.path == "/v1/chat/completions":
            return self._handle_chat(body)
        if self.path == "/v1/responses":
            return self._handle_responses(body)
        self._error(404, f"unknown path: {self.path}", "not_found")

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def _handle_completions(self, body: dict):
        try:
            prompt = body["prompt"]
            if not isinstance(prompt, str):
                raise ValueError("prompt must be a string")
            params, stream = self._params(body)
        except Exception as exc:
            return self._error(400, str(exc))
        rid = "cmpl-" + uuid.uuid4().hex
        if stream:
            def chunks():
                stopped = False
                for delta, _, s in _generate(
                    Handler.model, Handler.tokenizer, self._encode(prompt), **params
                ):
                    stopped = s
                    yield (None, {"id": rid, "object": "text_completion",
                                  "created": int(time.time()), "model": Handler.model_id,
                                  "choices": [{"index": 0, "text": delta,
                                               "finish_reason": None}]})
                yield (None, {"id": rid, "object": "text_completion",
                              "created": int(time.time()), "model": Handler.model_id,
                              "choices": [{"index": 0, "text": "",
                                           "finish_reason": "stop" if stopped else "length"}]})
            return self._stream(chunks())
        text, n, stopped, n_prompt = generate(
            Handler.model, Handler.tokenizer, prompt, **params
        )
        finish = "stop" if stopped else "length"
        self._send(200, {
            "id": rid, "object": "text_completion",
            "created": int(time.time()), "model": Handler.model_id,
            "choices": [{"index": 0, "text": text, "finish_reason": finish}],
            "usage": {"prompt_tokens": n_prompt, "completion_tokens": n,
                      "total_tokens": n_prompt + n},
        })

    def _handle_chat(self, body: dict):
        try:
            prompt = self._prompt_from(body)
            params, stream = self._params(body)
        except Exception as exc:
            return self._error(400, str(exc))
        rid = "chatcmpl-" + uuid.uuid4().hex
        if stream:
            def chunks():
                first = True
                stopped = False
                for delta, _, s in _generate(
                    Handler.model, Handler.tokenizer, self._encode(prompt), **params
                ):
                    stopped = s
                    delta_payload = {"role": "assistant"} if first else {}
                    first = False
                    yield (None, {"id": rid, "object": "chat.completion.chunk",
                                  "created": int(time.time()), "model": Handler.model_id,
                                  "choices": [{"index": 0,
                                               "delta": {**delta_payload, "content": delta},
                                               "finish_reason": None}]})
                yield (None, {"id": rid, "object": "chat.completion.chunk",
                              "created": int(time.time()), "model": Handler.model_id,
                              "choices": [{"index": 0, "delta": {},
                                           "finish_reason": "stop" if stopped else "length"}]})
            return self._stream(chunks())
        text, n, stopped, n_prompt = generate(
            Handler.model, Handler.tokenizer, prompt, **params
        )
        finish = "stop" if stopped else "length"
        self._send(200, {
            "id": rid, "object": "chat.completion",
            "created": int(time.time()), "model": Handler.model_id,
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": text},
                         "finish_reason": finish}],
            "usage": {"prompt_tokens": n_prompt, "completion_tokens": n,
                      "total_tokens": n_prompt + n},
        })

    def _handle_responses(self, body: dict):
        """OpenAI's newer Responses API (``/v1/responses``).

        Same continuation behaviour as the other endpoints; ``instructions`` and
        ``text.format`` are accepted and ignored (no instruction tuning, no
        structured output).  ``max_output_tokens`` maps to generation length.
        """
        try:
            prompt = self._responses_prompt(body)
            if "max_output_tokens" in body and "max_tokens" not in body:
                body = {**body, "max_tokens": body["max_output_tokens"]}
            params, stream = self._params(body)
        except Exception as exc:
            return self._error(400, str(exc))

        rid = "resp_" + uuid.uuid4().hex
        msg_id = "msg_" + uuid.uuid4().hex

        def _message_item(text: str) -> dict:
            return {
                "type": "message", "id": msg_id, "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }

        def _response_obj(text: str, n_in: int, n_out: int, status: str) -> dict:
            return {
                "id": rid, "object": "response", "created_at": int(time.time()),
                "status": status, "model": Handler.model_id,
                "output": [_message_item(text)] if status == "completed" else [],
                "output_text": text,
                "usage": {"input_tokens": n_in, "output_tokens": n_out,
                          "total_tokens": n_in + n_out},
            }

        if stream:
            def chunks():
                stopped = False
                full = ""
                n_out = 0
                n_in = len(Handler.tokenizer.encode(prompt))
                yield ("response.created", {
                    "type": "response.created",
                    "response": _response_obj("", n_in, 0, "in_progress"),
                })
                for delta, sampled, s in _generate(
                    Handler.model, Handler.tokenizer, self._encode(prompt), **params
                ):
                    stopped = s
                    n_out = sampled
                    full += delta
                    yield ("response.output_text.delta", {
                        "type": "response.output_text.delta",
                        "item_id": msg_id, "output_index": 0, "content_index": 0,
                        "delta": delta,
                    })
                yield ("response.output_text.done", {
                    "type": "response.output_text.done",
                    "item_id": msg_id, "output_index": 0, "content_index": 0,
                    "text": full,
                })
                yield ("response.output_item.done", {
                    "type": "response.output_item.done",
                    "output": _message_item(full),
                })
                yield ("response.completed", {
                    "type": "response.completed",
                    "response": _response_obj(full, n_in, n_out, "completed"),
                })
            return self._stream(chunks())

        text, n, _, n_prompt = generate(Handler.model, Handler.tokenizer, prompt, **params)
        self._send(200, _response_obj(text, n_prompt, n, "completed"))


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Serve the trained kimi3 model over an OpenAI-compatible API.",
    )
    ap.add_argument("--config", default="configs/shade.yaml")
    ap.add_argument("--checkpoint", default="runs/shade/shade.pt")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default=None,
                    help="cpu or cuda (default: cuda when available)")
    ap.add_argument("--name", default=None,
                    help="model id reported to clients (default: checkpoint stem)")
    args = ap.parse_args()

    config = Path(args.config) if Path(args.config).is_absolute() else ROOT / args.config
    checkpoint = Path(args.checkpoint) if Path(args.checkpoint).is_absolute() else ROOT / args.checkpoint
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    model, tok = load(config, checkpoint, device)
    Handler.model = model
    Handler.tokenizer = tok
    Handler.model_id = args.name or checkpoint.stem

    ui = ROOT / "scripts" / "ui.html"
    if ui.exists():
        Handler.ui_page = ui.read_text(encoding="utf-8")

    print(f"serving {Handler.model_id} "
          f"({model.num_parameters() / 1e6:.1f}M params) on {device}")
    print(f"  http://{args.host}:{args.port}/                (test page)")
    print(f"  http://{args.host}:{args.port}/v1/models")
    print(f"  http://{args.host}:{args.port}/v1/chat/completions")
    print(f"  http://{args.host}:{args.port}/v1/completions")
    print(f"  http://{args.host}:{args.port}/v1/responses")
    print("note: raw continuation model -- responses extend your prompt, "
          "they don't answer it")

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
