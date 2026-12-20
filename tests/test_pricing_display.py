"""Per-model prices with cache writes and the long-context tier; how reasoning summaries and costs are shown."""
from __future__ import annotations

import io
import json

import pytest
from rich.console import Console

from fakes import FakeResponses, call, developer_texts, load_runtime, make_session, say
from freehand import ui


def charge(tmp_path, model, usage, pricing=None):
    mod = load_runtime(tmp_path / "s")
    agent = mod.Agent(tmp_path / "s")
    agent.cfg.update(model=model, pricing_per_token=pricing)
    agent.account({"usage": usage})
    return agent.meta


def usage(inp, cached=0, written=0, out=0):
    return {"input_tokens": inp, "output_tokens": out,
            "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": written}}


def test_gpt_6_1_sol_bills_reads_writes_and_plain_input_separately(tmp_path):
    m = charge(tmp_path, "gpt-6.1-sol", usage(100_000, cached=80_000, written=15_000, out=2_000))
    expected = 5_000 * 2e-6 + 80_000 * 0.1e-6 + 15_000 * 2.5e-6 + 2_000 * 10e-6
    assert m["cost_usd"] == pytest.approx(expected) and m["cost_known"] is True
    assert m["cache_write_tokens"] == 15_000


@pytest.mark.parametrize("inp, expected", [
    (272_000, 62_000 * 8e-6 + 200_000 * 0.40e-6 + 10_000 * 10e-6 + 1_000 * 40e-6),
    (272_001, 62_001 * 16e-6 + 200_000 * 0.80e-6 + 10_000 * 20e-6 + 1_000 * 60e-6),
])
def test_gpt_6_3_astra_counts_cached_input_toward_the_long_context_tier(tmp_path, inp, expected):
    m = charge(tmp_path, "gpt-6.3-astra", usage(inp, cached=200_000, written=10_000, out=1_000))
    assert m["cost_known"] is True and m["cost_usd"] == pytest.approx(expected)


def test_requests_above_272k_input_use_the_long_context_rates(tmp_path):
    m = charge(tmp_path, "gpt-6-astra", usage(300_000, cached=200_000, out=1_000))
    assert m["cost_usd"] == pytest.approx(100_000 * 20e-6 + 200_000 * 2e-6 + 1_000 * 75e-6)


def test_a_flat_price_without_cache_write_bills_writes_as_plain_input(tmp_path):
    """An explicit flat rate without a cache write price bills writes as ordinary input."""
    flat = {"input": 1e-5, "cached_input": 1e-6, "output": 5e-5}
    m = charge(tmp_path, "gpt-6-astra", usage(10_000, cached=6_000, written=3_000, out=100), pricing=flat)
    assert m["cost_usd"] == pytest.approx(4_000 * 1e-5 + 6_000 * 1e-6 + 100 * 5e-5)


def test_model_sees_rates_then_disjoint_subcent_costs_on_the_next_request(tmp_path):
    srv = FakeResponses([[call("bash", 1, command="true")], [say("done")]])
    try:
        h = make_session(tmp_path, srv.url, model="gpt-6.3-astra", pricing_per_token=None, auth="chatgpt")
        a = load_runtime(h).Agent(h)
        a.credentials = lambda force_refresh=False: (None, "chatgpt")
        assert a.run() == 0
    finally:
        srv.close()
    initial, next_call = srv.requests
    prompt = initial["instructions"]
    assert next_call["instructions"] == prompt and "{api_rates}" not in prompt
    assert "Minimize total API cost without compromising the quality" in prompt
    assert "input $8, cached input $0.40, cache write $10, output $40, reasoning $40" in prompt
    assert "Above 272,000 input tokens" in prompt and "output $60, reasoning $60" in prompt
    status = developer_texts(next_call["input"])[-1]
    assert ("input 100 ($0.0008) | cached input 900 ($0.00036) | output 30 ($0.0012) | "
            "reasoning 20 ($0.0008) | total $0.00316") in status
    assert "cache write" not in status


def test_model_switch_and_resume_preserve_earlier_category_prices(tmp_path):
    srv = FakeResponses([[say("done")]])
    try:
        h = make_session(tmp_path, srv.url, model="gpt-6.3-astra", pricing_per_token=None)
        mod = load_runtime(h)
        a = mod.Agent(h)
        a.start()
        for _ in range(8):
            a.account({"usage": {**usage(125_000, cached=112_500, out=2500),
                                 "output_tokens_details": {"reasoning_tokens": 1000}}})
        assert ("input 100,000 ($0.80) | cached input 900,000 ($0.36) | output 12,000 ($0.48) | "
                "reasoning 8,000 ($0.32) | total $1.96") in a.status_line()
        a.account({"usage": usage(300_000, cached=200_000, written=10_000, out=1000)})
        a.save_meta()
        b = mod.Agent(h)
        assert b.start()
        b.cfg["model"] = "gpt-6.2-sol"
        assert b.submit("continue") == ("replied", "done")
        assert "input $2, cached input $0.10" in srv.requests[0]["instructions"]
        assert ("input 190,100 ($2.24) | cached input 1,100,900 ($0.52) | cache write 10,000 ($0.20) | "
                "output 13,030 ($0.54) | reasoning 8,020 ($0.32) | total $3.82") in b.status_line()
    finally:
        srv.close()


def test_custom_rates_and_cache_keepalive_use_the_same_accounting(tmp_path):
    pricing = {"input": 3e-6, "cached_input": 0.125e-6, "output": 9e-6}
    h = make_session(tmp_path, "http://127.0.0.1:1", model="gpt-6.3-astra", pricing_per_token=pricing)
    a = load_runtime(h).Agent(h)
    a.start()
    assert "input $3, cached input $0.125, output $9, reasoning $9" in a.prompt
    assert "272,000" not in a.prompt
    a.account({"usage": usage(110_000, cached=100_000, written=10_000)}, keepalive=True)
    assert a.meta["token_costs_usd"]["cached_input"] == pytest.approx(0.0125)
    assert "cache write 10,000 ($0.03)" in a.status_line() and "reasoning" not in a.status_line()


def test_unknown_prices_and_provider_only_totals_do_not_invent_a_breakdown(tmp_path):
    h = make_session(tmp_path, "http://127.0.0.1:1", pricing_per_token=None)
    a = load_runtime(h).Agent(h)
    a.start()
    assert "prices are unknown" in a.prompt and "$" not in a.prompt
    a.account({"usage": {**usage(100, cached=25, out=10), "cost_usd": 0.41}})
    assert "input 75 | cached input 25 | output 10 | total $0.41" in a.status_line()
    a.account({"usage": usage(50)})
    assert "$" not in a.status_line()


def test_old_metadata_does_not_reprice_previous_work(tmp_path):
    h = make_session(tmp_path, "http://127.0.0.1:1")
    a = load_runtime(h).Agent(h)
    (a.state_dir / "meta.json").write_text(json.dumps({"input_tokens": 10000, "cost_usd": 0.45}))
    a.start()
    a.account({"usage": usage(1000)})
    assert "input 11,000 | cached input 0 | output 0 | total $0.46" in a.status_line()


def summary_events(text):
    yield "response.reasoning_summary_part.added", {}
    for i in range(0, len(text), 7):
        yield "response.reasoning_summary_text.delta", {"delta": text[i:i + 7]}
    yield "response.reasoning_summary_part.done", {}
    yield "response.output_item.done", {"item": {"type": "reasoning"}}


@pytest.mark.parametrize("mode, title, body", [("titles", True, False), ("full", True, True), ("off", False, False)])
def test_reasoning_summaries_by_mode(mode, title, body):
    buf = io.StringIO()
    r = ui.Renderer(Console(file=buf, force_terminal=False, width=120), thinking=mode)
    for event, data in summary_events("**Exploring project requirements**\n\nI need to check Python 3.9 support."):
        r("stream", {"event": event, "data": data})
        if event.endswith("part.done"):
            assert buf.getvalue() == "" and r.title == "Exploring project requirements"   # in the activity line
    out = buf.getvalue()
    assert ("◇ Explored project requirements" in out) == title
    assert ("I need to check Python 3.9 support." in out) == body
    assert "**" not in out


def test_a_summary_without_a_title_shows_its_first_line():
    buf = io.StringIO()
    r = ui.Renderer(Console(file=buf, force_terminal=False, width=120), thinking="titles")
    for event, data in summary_events("Checking the tests first.\nThen the server."):
        r("stream", {"event": event, "data": data})
    assert "◇ Checked the tests first." in buf.getvalue() and "Then the server" not in buf.getvalue()


@pytest.mark.parametrize("title, done", [
    ("Clarifying terminal-bench4", "Clarified terminal-bench4"), ("Planning the fix", "Planned the fix"),
    ("Exploring caching options", "Explored caching options"), ("Reading and writing files", "Read and wrote files"),
    ("Rethinking the approach", "Rethought the approach"), ("Playing it safe", "Played it safe"),
    ("Agreeing on names", "Agreed on names"), ("Pricing details", "Pricing details"), ("Next steps", "Next steps"),
])
def test_finished_reasoning_titles_are_put_in_the_past_tense(title, done):
    assert ui.past_tense(title) == done


def test_an_interrupted_reasoning_step_keeps_its_title():
    buf = io.StringIO()
    r = ui.Renderer(Console(file=buf, force_terminal=False, width=120))
    r("stream", {"event": "response.reasoning_summary_text.delta", "data": {"delta": "**Checking the server**"}})
    r.interrupted()
    assert "◇ Checking the server" in buf.getvalue()


def test_context_edit_notice_reports_the_size_change():
    buf = io.StringIO()
    r = ui.Renderer(Console(file=buf, force_terminal=False, width=120))
    r("transcript_edit", {"when": "mid-turn", "before": 61, "after": 61, "bytes_before": 186_000, "bytes_after": 42_000,
                          "tokens_before": 48_200, "tokens_after_est": 10_884})
    assert " ◆ The model edited its own context · 48.2K → ≈10.9K tokens (-77%)" in buf.getvalue()


def test_plan_sign_in_cost_is_labelled_as_api_equivalent(tmp_path):
    mod = load_runtime(tmp_path / "s")
    agent = mod.Agent(tmp_path / "s")
    agent.meta.update(input_tokens=1000, cost_usd=0.42, auth="chatgpt")
    assert "≈$0.42 at API prices" in ui.status_text(agent)
    agent.meta["auth"] = "api_key"
    assert "· $0.42" in ui.status_text(agent) and "API prices" not in ui.status_text(agent)
