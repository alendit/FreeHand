"""Context window: from the model list (cached) or the built-in table, in the status line and bar; overflow."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler

import pytest

from fakes import FakeAuth, FakeResponses, call, developer_texts, say, load_runtime, make_session, send_json, transcript
from freehand import session, ui
from freehand.runtime import compaction
from test_runtime import serve


@pytest.mark.parametrize("keep_reasoning, retained", [(True, 50), (False, 30)])
def test_model_sees_context_through_visible_tool_results_and_separate_billed_counts(tmp_path, keep_reasoning, retained):
    srv = FakeResponses([[call("bash", 1, command="printf '%12000s' x"), call("bash", 2, command="echo hi")],
                         [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url, context_window=500000, keep_reasoning_items=keep_reasoning,
                         tool_output_max_chars=4000)
        agent = load_runtime(h).Agent(h)
        assert agent.run() == 0
    finally:
        srv.close()
    sent = srv.requests[1]["input"]
    results = [item for item in sent if item.get("type") == "function_call_output"]
    assert len(results) == 2 and "chars truncated" in results[0]["output"]
    estimate = 1000 + retained + compaction.estimate(results)
    status = next(t for t in developer_texts(sent) if "[harness] turn 1" in t)
    assert f"context ~{estimate:,}/500,000 | input 100 (" in status
    assert "cached input 900 (" in status and "output 30 (" in status and "reasoning 20 (" in status
    assert "total in" not in status and "last request" not in status
    assert agent.meta["input_tokens"] == 2001 and agent.meta["last_context_tokens"] == 1001
    assert f"context ~{1001 + retained:,}/500,000" in agent.status_line()


def test_mid_turn_edit_estimates_the_new_prefix_plus_this_exchange(tmp_path):
    h = make_session(tmp_path, "http://127.0.0.1:1")
    agent = load_runtime(h).Agent(h)
    agent.start()
    edited = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "short"}]}]

    def shorten(args, k):
        (h / "transcript.json").write_text(json.dumps({"items": edited}))
        return "x" * 4000

    def respond():
        if agent.meta["turn"] == 1:
            return {"status": "completed", "output": [call("bash", 1, command="true")],
                    "usage": {"input_tokens": 12000, "output_tokens": 200}}
        return {"status": "completed", "output": [say("ok")], "usage": {"input_tokens": 1800}}

    agent.tool_bash, agent.call_model = shorten, respond
    assert agent.submit("long" * 12000) == ("replied", "ok")
    notes = developer_texts(agent.items)
    status = next(t for t in notes if "[harness] turn 1" in t)
    assert "input 12,000" in status
    estimate = int(status.split("context ~")[1].split()[0].replace(",", ""))
    assert 1200 < estimate < 1500
    assert agent.meta["last_context_tokens"] == 1800 and 1800 < agent.context_est < 1900
    assert f"context ~{agent.context_est:,}" in agent.status_line()


def test_missing_usage_is_not_reported_as_a_measured_zero(tmp_path):
    h = make_session(tmp_path, "http://127.0.0.1:1", context_window=500000)
    agent = load_runtime(h).Agent(h)
    agent.start()
    agent.call_model = lambda: {"output": [say("ok")], "status": "completed"}
    assert agent.submit("hello") == ("replied", "ok")
    assert "context ~" in agent.status_line() and "last request" not in agent.status_line()
    assert agent.meta["last_context_tokens"] == agent.meta["input_tokens"] == 0


def test_benchmark_sessions_report_context_without_a_window(tmp_path):
    srv = FakeResponses([[call("bash", 1, command="true")], [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    status = [t for t in developer_texts(transcript(h)) if "[harness] turn 1" in t][0]
    assert "context ~1," in status and "/" not in status


def test_new_sessions_take_the_window_from_the_cache_then_the_table(tmp_path, monkeypatch):
    d = session.create(tmp_path, interactive=True, overrides={"model": "gpt-6-astra"})
    assert json.loads((d / "config.json").read_text())["context_window"] == 272000
    fake = FakeAuth()
    try:
        session.refresh_models("t", fake.url + "/v1")           # the fake lists gpt-6.1-sol without a window
    finally:
        fake.close()
    cache = json.loads((session.auth.home() / "models.json").read_text())
    assert "gpt-6.1-sol" in cache["models"] and cache["fetched"] > 0
    cache["models"]["gpt-6.1-sol"]["context_window"] = 123456
    (session.auth.home() / "models.json").write_text(json.dumps(cache))
    d2 = session.create(tmp_path, interactive=True, overrides={"model": "gpt-6.1-sol"})
    assert json.loads((d2 / "config.json").read_text())["context_window"] == 123456
    assert session.context_window("unknown-model") is None


def test_an_overflow_ends_the_turn_as_context_full(tmp_path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            send_json(self, 400, {"error": {"code": "context_length_exceeded", "type": "invalid_request_error",
                                            "message": "Your input exceeds the context window of this model."}})

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url, context_window=272000)
        agent = load_runtime(h).Agent(h)
        agent.start()
        status, summary = agent.submit("hello")
    finally:
        server.shutdown()
        server.server_close()
    assert status == "context_full" and "272,000" in summary


FM_OVERFLOW = {"error": {"message": "The session's transcript exceeded the model's context size.",
                         "type": "server_error", "code": "500"}}


@pytest.mark.parametrize("stream", [True, False])
def test_apple_fm_overflow_is_context_full_and_not_retried(tmp_path, stream):
    # `fm serve` reports overflow as a server error: in-stream after HTTP 200, or HTTP 500 without streaming.
    # Each retry would resend the whole conversation against Apple's daily PCC quota.
    posts = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            posts.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            if not stream:
                return send_json(self, 500, FM_OVERFLOW)
            data = (b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n'
                    b"event: error\ndata: " + json.dumps(FM_OVERFLOW).encode() + b"\n\n")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url, provider="openai-chat", model="pcc", auth="none", stream=stream,
                         context_window=32768)
        agent = load_runtime(h).Agent(h)
        agent.start()
        status, summary = agent.submit("hello")
    finally:
        server.shutdown()
        server.server_close()
    assert status == "context_full" and "32,768" in summary
    assert len(posts) == 1


def test_status_bar_shows_used_over_window(tmp_path):
    h = make_session(tmp_path, "http://127.0.0.1:1", context_window=500000, model="gpt-6.1-sol")
    agent = load_runtime(h).Agent(h)
    agent.start()
    agent.meta["last_context_tokens"] = 450000
    assert "context 450.0K/500.0K (90%)" in ui.status_text(agent)


def test_every_current_claude_model_through_a_gateway_has_its_window():
    # a model without a window has no context meter, and the model is never told how full its context is
    for name in ("claude-sonnet-4-6", "claude-opus-4-7", "claude-opus-4-6", "claude-opus-4-8", "claude-haiku-5-5"):
        assert session.context_window(f"gw-anthropic-{name}") == 1000000, name
    assert session.context_window("gw-anthropic-claude-haiku-4-5") == 200000


def test_every_claude_or_gpt_model_with_a_window_has_a_price():
    # The two tables are kept by hand; a model in one and not the other showed no cost (sonnet-4-6 did)
    from freehand.runtime import agent
    missing = [m for m in session.CONTEXT_WINDOWS if m.startswith(("claude-", "gpt-")) and m not in agent.PRICING]
    assert not missing, missing
