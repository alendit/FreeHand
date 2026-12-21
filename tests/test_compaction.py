"""Opt-in summaries use only scripted APIs, and preserve usable native history."""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

import pytest

from fakes import FakeResponses, call, load_runtime, make_session, say, transcript
from fake_providers import FakeAnthropic, FakeChat, text as anthropic_text, thinking, tool_use
from freehand import session
from freehand.runtime import calltrace, compaction as c, providers


def user(text):
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


def history(provider="openai-responses"):
    items = [user("old user request\n" + "x" * 12000), say("old progress\n" + "y" * 6000),
             user("recent request\n" + "z" * 1200)]
    return providers.convert(items, providers.RESPONSES, provider)


def agent(tmp_path, url="http://127.0.0.1:1", provider=providers.RESPONSES, **config):
    opts = {"enabled": True, "threshold_tokens": 2000, "keep_recent_tokens": 200}
    opts.update(config.pop("compaction", {}))
    h = make_session(tmp_path, url, provider=provider, compaction=opts, **config)
    mod = load_runtime(h)
    a = mod.Agent(h)
    a.load_config()
    a.provider = mod._providers.get(provider)
    a.credentials = lambda force_refresh=False: ("test-key", "api_key")
    a.load_prompt()
    a.items = history(provider)
    a.save_transcript()
    a.save_meta()
    return a, mod


@pytest.mark.parametrize("encrypted", ["opaque-summary", ""])
def test_chatgpt_compact_command_after_complete_exchange(tmp_path, encrypted):
    from freehand import control, ui
    guidance = "Aim for 8,000 tokens. Keep the exact error, discard the logs."
    compact = call("bash", 1, command=f"{session.own_command()} compact '{guidance}'")
    item = {"type": "compaction", "id": "summary", "encrypted_content": encrypted}

    def summarize(body):
        a.queue_message("a follow-up")
        return [item]

    sibling = call("bash", 2, command="echo hello")
    server = FakeResponses([[say("Checking the build"), compact, sibling], summarize, [say("finished")]])
    try:
        a, _ = agent(tmp_path, server.url, auth="chatgpt", compaction={"enabled": False})
        a.credentials = lambda force_refresh=False: (None, "chatgpt")
        events = []
        a.observer = lambda kind, data: events.append((kind, data))
        assert a.run_turn(interactive=True) == ("replied", "finished")
    finally:
        server.close()
    initial, summary, resumed = server.requests
    assert server.paths == ["/responses"] * 3 and a.meta["model_calls"] == 3
    assert "`--keep 1,5,12-16,21`" in initial["instructions"] and "transcript.json" not in initial["instructions"]
    assert f"`{session.own_command()} compact [INSTRUCTIONS]`" in initial["instructions"]
    assert "Give the summarizer specific instructions" in initial["instructions"]
    assert "target summary length; the default is about 4,000 tokens" in initial["instructions"]
    assert "full context again as input (cached prefix discounted) and the summary as output" in initial["instructions"]
    assert "Keep the Bash calls and exact results you still need" in initial["instructions"]
    assert "longest input prefix" in initial["instructions"] and "first changed token" in initial["instructions"]
    assert resumed["instructions"] == initial["instructions"]
    suffix = [providers.Responses().note(guidance), {"type": "compaction_trigger"}]
    assert summary == {**initial, "input": initial["input"] + suffix}
    assert resumed["input"][-1] == user("a follow-up")
    trace = calltrace.Reader(a.trace.dir)
    records = [json.loads(line) for line in (a.log_dir / "journal.jsonl").read_text().splitlines()]
    calls = [e for e in records if e["kind"] == "model_call"]
    assert all(e["context_strategy"] == "native_compaction" for e in calls)
    tools = [e for e in records if e["kind"] == "tool_call"]
    assert [e["call_id"] for e in tools] == [compact["call_id"], sibling["call_id"]]
    assert guidance in tools[0]["args"] and len([e for e in records if e["kind"] == "tool_result"]) == 2
    event = next(e for e in records if e["kind"] in ("compaction", "compaction_failed"))
    assert event["method"] == "native_compaction" and event["guided"]
    assert event["previous_request_id"] == calls[0]["request_id"]
    assert event["previous_input_tokens"] == calls[0]["input_tokens"]
    assert calls[1]["purpose"] == "compaction" and calls[1]["input_tokens"] == 1001
    assert trace.requests[2]["change_id"] == calls[1]["change_id"] == event["change_id"]
    if encrypted:
        assert calls[2]["after_changes"] == trace.requests[3]["after_changes"] == [event["change_id"]]
        assert trace.edits[0]["method"] == "native_compaction" and calls[2]["input_tokens"] == 1002
        assert resumed["input"][:3] == [initial["input"][0], initial["input"][2], item]
        tool, result, resume = resumed["input"][3:-1]
        assert tool["call_id"] == result["call_id"] == sibling["call_id"]
        assert result["output"].startswith("hello") and result["output"].endswith("[bash 2]")
        # The unprocessed sibling exchange contributes to the resumed context, not the summary cost.
        estimate = c.estimate_input(a, a.items[:2] + a.items[3:5]) + 30
        assert event["estimated_tokens_after"] == estimate
        assert f"estimated context {estimate:,} tokens" in c.text(resume["content"])
        assert "last request context 1,002 tokens | estimated now 1,052 tokens" in a.status_line()
        assert event["retained_users"] == 2 and event["retained_calls"] == 0
        assert guidance not in str(resumed) and "Checking the build" not in str(resumed)
        assert transcript(a.h)[2] == item and not list(a.out_dir.glob("compaction-*.json"))
        assert "archive" not in event
        note = "The model compacted its context · 1,000 → 1,002 tokens"
        assert [ui.compaction_note(d) for k, d in events if k == "compaction"] == [note]
        assert [e["note"] for e in control.history(a.h) if e["type"] == "compaction"] == [note]
    else:
        assert not trace.edits and "after_changes" not in calls[2]
        assert resumed["input"][:len(initial["input"])] == initial["input"]
        reasoning, reply, first, second, receipt, result, status = resumed["input"][len(initial["input"]):-2]
        assert reasoning["encrypted_content"] == "enc0" and "Checking the build" in str(reply)
        assert first["call_id"] == receipt["call_id"] == compact["call_id"]
        assert second["call_id"] == result["call_id"] == sibling["call_id"]
        assert status["role"] == "developer"
        assert "Compaction failed" in str(resumed["input"][-2])
        assert not list(a.out_dir.glob("compaction-*.json"))


def test_native_repeated_compaction_reuses_frame_and_preserves_only_one_checkpoint(tmp_path):
    command = session.own_command() + " compact"
    first = {"type": "compaction", "encrypted_content": "one", "id": "first"}
    second = {"type": "compaction", "encrypted_content": "two", "id": "second"}

    def again(body):
        a.queue_message("new goal")
        return [say("not a reply"), first, call("bash", 3, command="exit 1")]

    server = FakeResponses([[call("bash", 1, command=command)], again,
                            [call("bash", 2, command=command + " 'keep tests'")], [second], [say("done")]])
    try:
        a, _ = agent(tmp_path, server.url, auth="chatgpt", compaction={"enabled": False})
        a.credentials = lambda force_refresh=False: (None, "chatgpt")
        assert a.run_turn() == ("done", "done")
    finally:
        server.close()
    initial, one, next_call, two, final = server.requests
    for request in server.requests:
        assert {**request, "input": []} == {**initial, "input": []}
    trigger = {"type": "compaction_trigger"}
    assert one["input"] == [*initial["input"], trigger]
    assert two["input"] == [*next_call["input"], providers.Responses().note("keep tests"), trigger]
    users = [initial["input"][0], initial["input"][2]]
    assert next_call["input"][:-2] == [*users, first]
    assert next_call["input"][-1] == user("new goal")
    assert "context not yet measured" in c.text(next_call["input"][-2]["content"])
    trace = calltrace.Reader(a.trace.dir)
    result, note = [trace.blobs[h] for h in trace.edits[1]["removed"][-2:]]
    estimate = 1002 + 50 + c.estimate([result])
    status = c.text(note["content"])
    assert f"last request context 1,002 tokens | estimated now {estimate:,} tokens" in status
    assert final["input"][:-1] == [*users, user("new goal"), second]
    assert a.meta["tool_calls"] == 2 and "keep tests" not in str(final)


def test_native_compaction_delivers_same_turn_user_and_image_after_checkpoint(tmp_path):
    from test_anthropic_images import PNG
    cmd = session.own_command()
    item = {"type": "compaction", "encrypted_content": "opaque"}
    server = FakeResponses([
        [user("steered message"), call("bash", 1, command=f"{cmd} compact 'obsolete'"),
         call("bash", 2, command=f"{cmd} view-image demo.png"), call("bash", 3, command=f"{cmd} compact 'latest'")],
        [item], [say("done")]])
    try:
        a, _ = agent(tmp_path, server.url, auth="chatgpt", compaction={"enabled": False})
        a.credentials = lambda force_refresh=False: (None, "chatgpt")
        (tmp_path / "work" / "demo.png").write_bytes(PNG)
        assert a.run_turn() == ("done", "done")
    finally:
        server.close()
    first, summary, resumed = server.requests
    assert summary["input"] == [*first["input"], providers.Responses().note("latest"), {"type": "compaction_trigger"}]
    assert resumed["input"][:3] == [first["input"][0], first["input"][2], item]
    steered, tool, result, image, note = resumed["input"][3:]
    assert steered == user("steered message")
    assert tool["call_id"] == result["call_id"] == "call_bash_2"
    assert image["content"][0]["image_url"].startswith("data:image/png;base64,")
    assert "Context compacted" in c.text(note["content"])


def test_native_compaction_defers_to_mid_turn_edit(tmp_path):
    def edit(body):
        (a.h / "transcript.json").write_text(json.dumps({"items": [user("edited")]}))
        return [call("bash", 1, command=f"{session.own_command()} compact")]

    server = FakeResponses([edit, [say("done")]])
    try:
        a, _ = agent(tmp_path, server.url, auth="chatgpt", compaction={"enabled": False})
        a.credentials = lambda force_refresh=False: (None, "chatgpt")
        assert a.run_turn() == ("done", "done")
    finally:
        server.close()
    _, resumed = server.requests
    assert resumed["input"][0] == user("edited")
    assert "Compaction failed" in c.text(resumed["input"][-1]["content"])


def test_native_checkpoint_requires_one_completed_non_refused_summary():
    checkpoint = {"type": "compaction", "id": "unique", "encrypted_content": "opaque"}
    refusal = {"type": "message", "content": [{"type": "refusal"}]}
    valid = {"status": "completed", "output": [checkpoint]}
    alias = {**checkpoint, "type": "compaction_summary"}
    assert c.native_checkpoint({**valid, "output": [alias]}) == checkpoint
    for overrides in ({"status": "incomplete"}, {"refusal": {}}, {"output": [refusal, checkpoint]},
                      {"output": [checkpoint, alias]}, {"output": [say("not a checkpoint")]}, {"output": [None]},
                      {"output": [{**checkpoint, "encrypted_content": " "}]}):
        with pytest.raises(ValueError, match="compaction item"):
            c.native_checkpoint({**valid, **overrides})


def test_native_checkpoint_estimate_uses_only_attributed_output_when_trigger_returns_other_items():
    checkpoint = {"type": "compaction", "id": "cmp", "encrypted_content": "opaque" * 10000}
    usage = {"input_tokens": 130000, "output_tokens": 5000}
    response = {"output": [say("unrelated output"), checkpoint], "usage": usage}
    assert c.checkpoint_tokens(response, checkpoint) is None
    usage["attribution"] = {"items": {"cmp": {"output_tokens": 4321}}}
    assert c.checkpoint_tokens(response, checkpoint) == 4321
    assert c.checkpoint_tokens({"output": [checkpoint]}, checkpoint) is None


def test_native_user_budget_preserves_whole_recent_inputs_not_viewed_images_or_summaries():
    image = {"type": "input_image", "image_url": "freehand-image:example"}
    attached = user("question about this image")
    attached["content"].append(image)
    viewed = {"type": "message", "role": "user", "content": [image]}
    recent = user("continue")
    items = [user("old" * 4000), user(c.PREFIX + "earlier" + c.SUFFIX), attached, viewed, recent]
    assert c.native_history(items, 8000, set()) == [attached, recent]
    assert c.native_history(items, None, set()) == [items[0], attached, recent]
    assert c.native_history(items, 1000, set()) == [recent]


def test_keep_combines_ids_inclusive_ranges_and_legacy_addresses():
    from freehand.cli import _keep_calls

    refs = {str(n): f"call_{n}" for n in range(1, 22)}
    refs["2:1"] = "call_5"
    expected = {f"call_{n}" for n in (1, 5, 12, 13, 14, 15, 16, 21)}
    assert _keep_calls(["1,5,12-16,21"], refs) == expected
    assert _keep_calls(["21,12-15", "14-16,1,2:1"], refs) == expected


@pytest.mark.parametrize("selection", ["", "1,", "1,,3", "0", "3-1", "1-", "1--3", "1-3", "1-999999999999"])
def test_keep_rejects_bad_lists_and_missing_ids_inside_ranges(selection):
    from freehand.cli import _keep_calls

    with pytest.raises(ValueError, match="--keep"):
        _keep_calls([selection], {"1": "one", "3": "three"})


def test_chatgpt_keep_carries_only_selected_active_exchanges_once(tmp_path):
    command = session.own_command() + " compact"
    first = {"type": "compaction", "encrypted_content": "one"}
    second = {"type": "compaction", "encrypted_content": "two"}
    server = FakeResponses([
        [call("bash", 1, command="echo other"), call("bash", 2, command="echo selected")],
        [call("bash", 3, command="echo another")],
        [call("bash", 4, command=command + " --keep 3,2-3 --keep 1:2 'keep findings'")], [first],
        [call("bash", 5, command=command + " --keep 1-3")],
        [call("bash", 6, command=command + " --keep bogus")],
        [call("bash", 7, command=command)], [second], [say("done")]])
    try:
        a, _ = agent(tmp_path, server.url, auth="chatgpt", compaction={"enabled": False})
        a.credentials = lambda force_refresh=False: (None, "chatgpt")
        assert a.run_turn() == ("done", "done")
    finally:
        server.close()
    initial, _, prior, summary, resumed, missing, invalid, _, final = server.requests
    assert summary["input"] == [*prior["input"], providers.Responses().note("keep findings"),
                                {"type": "compaction_trigger"}]
    users = [initial["input"][0], initial["input"][2]]
    selected = [item for item in summary["input"] if item.get("call_id") in ("call_bash_2", "call_bash_3")]
    assert len(selected) == 4
    assert selected[1]["output"].endswith("[bash 2]")
    assert selected[3]["output"].endswith("[bash 3]")
    assert resumed["input"][:-1] == [*users, *selected, first]
    assert "no longer in the active context" in missing["input"][-2]["output"]
    assert "unknown --keep" in invalid["input"][-2]["output"]
    assert final["input"][:-1] == [*users, second]
    assert [edit["retained_calls"] for edit in calltrace.Reader(a.trace.dir).edits] == [2, 0]


@pytest.mark.parametrize("counters", ["current", "missing", "stale"])
def test_bash_id_survives_compaction_and_restart(tmp_path, counters):
    compact = session.own_command() + " compact --keep 2"
    first = {"type": "compaction", "encrypted_content": "one"}
    second = {"type": "compaction", "encrypted_content": "two"}
    server = FakeResponses([
        [call("bash", 10, command="echo other"), call("bash", 11, command="echo selected; exit 1")],
        [call("bash", 12, command=compact)], [first], [say("paused")],
        [call("bash", 13, command=compact)], [second], [say("done")]])
    try:
        a, mod = agent(tmp_path, server.url, auth="chatgpt", compaction={"enabled": False})
        a.credentials = lambda force_refresh=False: (None, "chatgpt")
        assert a.run_turn() == ("done", "paused")
        meta = a.state_dir / "meta.json"
        if counters == "missing":
            meta.unlink()
        elif counters == "stale":
            meta.write_text(json.dumps({"turn": 1, "tool_calls": 2, "transcript_sha": "older"}))
        resumed = mod.Agent(a.h)
        resumed.credentials = a.credentials
        assert resumed.start()
        assert resumed.submit("continue") == ("replied", "done")
    finally:
        server.close()
    _, calls, _, after_first, _, summary, final = server.requests
    results = [i for i in calls["input"] if i.get("type") == "function_call_output"]
    assert results[0]["output"].endswith("[bash 1]")
    assert results[1]["output"].endswith("[bash 2]") and "[exit 1," in results[1]["output"]
    for request in (after_first, final):
        assert [i for i in request["input"] if i.get("type") == "function_call_output"] == results[1:]
    assert summary["input"][-1] == {"type": "compaction_trigger"}
    trace = calltrace.Reader(resumed.trace.dir)
    assert any(trace.blobs[h].get("output", "").endswith("[bash 4]") for h in trace.edits[-1]["removed"])


def test_native_keep_rejects_broken_pairs_or_displacing_user_input():
    tool = call("bash", 1, command="echo ok")
    result = providers.Responses().tool_result(tool["call_id"], "ok")
    keep = {tool["call_id"]}
    for broken in ([tool], [result], [result, tool], [tool, tool, result], [tool, result, result]):
        with pytest.raises(ValueError):
            c.native_history(broken, None, keep)
    goal = user("q" * 350)
    with pytest.raises(ValueError, match="budget"):
        c.native_history([tool, result, goal], 400, keep)
    assert c.native_history([tool, result, goal], 4000, keep) == [tool, result, goal]


def test_chatgpt_view_image_appends_after_tool_result(tmp_path):
    from test_anthropic_images import PNG
    command = f"{session.own_command()} view-image 'screen shot.png'"
    server = FakeResponses([[call("bash", 1, command=command)], [say("finished")]])
    try:
        a, _ = agent(tmp_path, server.url, auth="chatgpt", compaction={"enabled": False})
        a.credentials = lambda force_refresh=False: (None, "chatgpt")
        (tmp_path / "work" / "screen shot.png").write_bytes(PNG)
        assert a.run_turn() == ("done", "finished")
    finally:
        server.close()
    first, second = server.requests
    assert command.split(" '")[0] in first["instructions"]
    assert second["input"][:len(first["input"])] == first["input"]
    reasoning, tool, result, image, _ = second["input"][len(first["input"]):]
    assert reasoning["encrypted_content"] == "enc0" and tool["call_id"] == result["call_id"]
    assert image["content"][0]["image_url"].startswith("data:image/png;base64,")
    estimate = 1050 + c.estimate([result, image])
    assert f"estimated now {estimate:,} tokens" in c.text(second["input"][-1]["content"])
    assert not a.meta["transcript_edits"]
    trace = calltrace.Reader(a.trace.dir)
    viewed = next(n for n in trace.notes if n["kind"] == "image_append")
    assert trace.requests[2]["after_changes"] == [viewed["change_id"]]


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.ANTHROPIC])
def test_summary_and_continuation_use_current_provider_and_preserve_tail(tmp_path, provider):
    server = {providers.RESPONSES: lambda: FakeResponses([[say("checkpoint")], [say("finished")]]),
              providers.CHAT: lambda: FakeChat([{"content": "checkpoint"}, {"content": "finished"}]),
              providers.ANTHROPIC: lambda: FakeAnthropic([[anthropic_text("checkpoint")],
                                                        [anthropic_text("finished")]])}[provider]()
    try:
        a, _ = agent(tmp_path, server.url, provider, reasoning_effort="low")
        events = []
        a.observer = lambda kind, data: events.append((kind, data))
        original = copy.deepcopy(a.items)
        status, reply = a.run_turn(interactive=True)
        assert (status, reply) == ("replied", "finished")
        assert len(server.requests) == 2
        assert not server.requests[0].get("tools")
        assert server.requests[1]["tools"]
        assert server.requests[0]["model"] == server.requests[1]["model"]
        assert a.items[1] == original[-1]
        assert c.text(a.items[0]["content"]) == c.PREFIX + "checkpoint" + c.SUFFIX
        assert not list(a.out_dir.glob("compaction-*.json"))
        trace = calltrace.Reader(a.trace.dir)
        assert original[0] in [trace.blobs[h] for h in trace.edits[0]["removed"]]
        assert a.meta["model_calls"] == 2
        assert a.meta["input_tokens"] >= 2000
        assert [x for x in events if x[0] == "compaction"]
        streamed = str([x for x in events if x[0] == "stream"])
        assert "checkpoint" not in streamed
        assert "finished" in streamed
        assert c.context_tokens(a) >= a.meta["last_context_tokens"]
        records = [json.loads(line) for line in (a.log_dir / "journal.jsonl").read_text().splitlines()]
        assert len([r for r in records if r.get("purpose") == "compaction"]) == 1
    finally:
        server.close()


def test_anthropic_continues_after_compaction_without_stale_thinking(tmp_path):
    def respond(body):
        if not body.get("tools"):
            return [anthropic_text("checkpoint")]
        if "old-signature" in str(body["messages"]) or "old-redaction" in str(body["messages"]):
            return "error", 400, {"error": {"type": "invalid_request_error", "message": "Invalid thinking signature"}}
        return [anthropic_text("finished")]

    server = FakeAnthropic([respond] * 9)
    try:
        a, _ = agent(tmp_path, server.url, providers.ANTHROPIC, max_turns=3)
        tool = tool_use("bash", 1, command="true")
        a.items.extend([
            {"role": "assistant", "content": [thinking("recent", "old-signature"),
                                              {"type": "redacted_thinking", "data": "old-redaction"},
                                              anthropic_text("progress"), tool]},
            a.provider.tool_result(tool["id"], "output" * 200),
        ])
        a.save_transcript()
        original = copy.deepcopy(a.items)
        assert a.run_turn(interactive=True) == ("replied", "finished")
        assert [bool(r.get("tools")) for r in server.requests] == [False, False, True]
        assert a.items[1]["content"] == [anthropic_text("progress"), tool]
        assert a.items[2] == original[-1]
        assert not list(a.out_dir.glob("compaction-*.json"))
        trace = calltrace.Reader(a.trace.dir)
        assert original[-2] in [trace.blobs[h] for h in trace.edits[0]["removed"]]
    finally:
        server.close()


@pytest.mark.parametrize("mode", ["threshold", "fallback", "overflow"])
def test_rejected_compaction_restores_history_and_stops_before_paying_again(tmp_path, mode):
    a, mod = agent(tmp_path, max_turns=4, compaction={"enabled": mode == "threshold"})
    if mode == "fallback":
        a.cfg["context_window"] = c.context_tokens(a) + 1000
    original = copy.deepcopy(a.items)
    a.queue_message("first follow-up")
    seen = []

    def respond():
        seen.append(a._compacting)
        if a._compacting:
            if mode == "overflow":
                a.queue_message("during forced summary")
            return {"status": "completed", "output": [say("checkpoint")], "usage": {"input_tokens": 100}}
        if mode == "overflow" and len(seen) == 1:
            raise mod.ModelError(400, "prompt is too long")
        raise mod.ModelError(400, "messages.1.content: invalid type")

    a.call_model = respond
    status, reason = a.run_turn(interactive=True)
    assert status == "error" and "compact" in reason and "invalid type" in reason
    assert seen == ([False] if mode == "overflow" else []) + [True, False]
    expected = original + [user("first follow-up")]
    if mode == "overflow":
        expected.append(user("during forced summary"))
    assert transcript(a.h) == a.items == expected
    assert not a.edited_pending and a.meta["model_calls"] == 1 and a.meta["cost_usd"] > 0
    trace = calltrace.Reader(a.trace.dir)
    assert trace.edits[0]["method"] == "rolling_summary" and trace.edits[0]["reason"] == mode
    assert trace.notes[-1]["kind"] == "transcript_revert"
    assert trace.notes[-1]["changes"] == [trace.edits[0]["change_id"]]
    assert not list(a.out_dir.glob("compaction-*.json"))
    assert "pending_compaction" not in a.meta
    resumed = mod.Agent(a.h)
    assert resumed.start() and resumed.items == expected and not resumed.edited_pending


def test_rejected_compaction_does_not_promote_a_pending_manual_edit(tmp_path):
    a, mod = agent(tmp_path, max_turns=3)
    accepted = copy.deepcopy(a.items)
    edited = accepted + [user("unverified edit")]
    (a.h / "transcript.json").write_text(json.dumps({"items": edited}))

    def respond():
        if a._compacting:
            return {"status": "completed", "output": [say("checkpoint")]}
        raise mod.ModelError(422, "messages.1.content: invalid type")

    a.call_model = respond
    assert a.run_turn()[0] == "error"
    assert a.edited_pending and transcript(a.h)[:len(edited)] == edited
    trace = calltrace.Reader(a.trace.dir)
    assert a.meta["pending_context_changes"] == [trace.edits[0]["change_id"]]
    assert trace.notes[-1]["changes"] == [trace.edits[1]["change_id"]]
    assert json.loads((a.state_dir / "transcript.last_good.json").read_text())["items"] == accepted


def test_accepted_continuation_allows_compaction_again_after_progress(tmp_path):
    a, _ = agent(tmp_path, max_turns=3)
    seen = []

    def respond():
        seen.append(a._compacting)
        if a._compacting:
            output = say("checkpoint")
        elif seen.count(False) == 1:
            a.queue_message("next request" + "x" * 1200)
            output = call("bash", 1, command="true")
        else:
            output = say("finished")
        return {"status": "completed", "output": [output], "usage": {"input_tokens": 3000}}

    a.call_model = respond
    assert a.run_turn() == ("done", "finished")
    assert seen == [True, False, True, False]


def test_disabled_keeps_existing_behavior(tmp_path):
    server = FakeResponses([[say("normal reply")]])
    try:
        a, _ = agent(tmp_path, server.url, compaction={"enabled": False})
        before = copy.deepcopy(a.items)
        expected = a.provider.body(a, False)["input"]
        assert a.run_turn(interactive=True) == ("replied", "normal reply")
        assert len(server.requests) == 1
        assert server.requests[0]["input"] == expected
        assert a.items[:len(before)] == before
        assert not list(a.out_dir.glob("compaction-*.json"))
        assert "compaction_usage" not in a.meta
    finally:
        server.close()


def test_defaults_and_thresholds():
    assert c.settings({})["enabled"] is False
    cfg = {"context_window": 200000, "compaction": {"enabled": True}}
    assert c.threshold(cfg, c.settings(cfg)) == 183616
    cfg["compaction"].update(threshold_tokens=100000, model_overrides={
        "anthropic/my-model": {"threshold_tokens": 80000, "keep_recent_tokens": 12000}})
    assert c.threshold(cfg, c.settings(cfg)) == 100000
    cfg.update(provider="anthropic", model="my-model")
    assert c.threshold(cfg, c.settings(cfg)) == 80000
    assert c.settings(cfg)["keep_recent_tokens"] == 12000
    assert c.threshold({}, c.settings({})) is None
    assert c.threshold({}, c.settings({"compaction": {"threshold_tokens": 1000}})) == 1000


@pytest.mark.parametrize("value", [True, [], {"enabled": "true"}, {"threshold_tokens": 0},
                                  {"keep_recent_tokens": -1}, {"reserve_tokens": True},
                                  {"threshold_tokens": 1.5}, {"threshold_tokens": 2**53},
                                  {"model_overrides": []}, {"model_overrides": {"bad": {}}},
                                  {"model_overrides": {"p/m": {"enabled": False}}}, {"typo": 1}])
def test_invalid_settings(value):
    with pytest.raises(ValueError):
        c.validate(value)


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.ANTHROPIC])
def test_split_keeps_tool_pairs_and_native_reasoning(provider):
    items = [user("earlier task"), say("earlier answer"), user("current task"),
             {"type": "reasoning", "summary": [{"type": "summary_text", "text": "private thought"}],
              "encrypted_content": "do not summarize"}, call("bash", 1, command="cat file"),
             {"type": "function_call_output", "call_id": "call_bash_1", "output": "a" * 12000},
             {"type": "reasoning", "summary": [], "encrypted_content": "recent thought"},
             call("bash", 2, command="echo next"),
             {"type": "function_call_output", "call_id": "call_bash_2", "output": "b" * 1200}]
    native = providers.convert(items, providers.RESPONSES, provider)
    result = c.prepare(native, 200)
    assert result and result["prefix"]
    assert "current task" in c.serialize(result["prefix"], providers.get(provider))
    assert "earlier task" in c.serialize(result["history"], providers.get(provider))
    kept = c.serialize(result["kept"], providers.get(provider))
    assert "echo next" in kept and "b" * 1200 in kept
    assert not providers.get(provider).open_calls(result["kept"])
    assert result["kept"] == native[result["cut"]:]
    summary_input = c.serialize(native, providers.get(provider))
    assert "do not summarize" not in summary_input and "private thought" not in summary_input
    assert "a" * 2000 in summary_input and "a" * 2001 not in summary_input
    assert "truncated" in summary_input


@pytest.mark.parametrize("capped", [False, True])
def test_split_and_rolling_summary(tmp_path, capped):
    srv = FakeResponses([[say("updated history")], [say("task checkpoint")]])
    try:
        a, _ = agent(tmp_path, srv.url, max_cost_usd=0.00001 if capped else None)
        a.items = [user(c.PREFIX + "previous checkpoint" + c.SUFFIX), user("old request"),
                   say("old answer"), user("current request"), call("bash", 1, command="cat log"),
                   {"type": "function_call_output", "call_id": "call_bash_1", "output": "a" * 14000},
                   call("bash", 2, command="tail log"),
                   {"type": "function_call_output", "call_id": "call_bash_2", "output": "b" * 1200}]
        a.save_transcript()
        if capped:
            original = copy.deepcopy(a.items)
            assert a.run_turn()[0] == "stopped_max_cost"
            assert len(srv.requests) == 1 and a.items == original
            return
        assert a.compact_context()
        assert len(srv.requests) == 2
        assert "previous checkpoint" in str(srv.requests[0]["input"])
        assert "current request" in str(srv.requests[1]["input"])
        assert "updated history" in c.text(a.items[0]["content"])
        assert "task checkpoint" in c.text(a.items[0]["content"])
    finally:
        srv.close()


@pytest.mark.parametrize("bad", ["empty", "incomplete", "refusal", "tool", "large", "error", "cancel"])
def test_failed_summary_keeps_original_context_and_settings(tmp_path, bad):
    a, mod = agent(tmp_path)
    original = copy.deepcopy(a.items)
    original_cfg, original_prompt = a.cfg, a.prompt
    a.meta["last_context_tokens"] = 5000
    a.request_ends = [1, 2]
    def respond():
        if bad == "cancel":
            raise mod.Cancelled()
        if bad == "error":
            raise mod.ModelError(400, "summary request failed")
        output = [call("bash", 9, command="false")] if bad == "tool" else [say(
            "" if bad == "empty" else "z" * 30000 if bad == "large" else "checkpoint")]
        return {"status": "incomplete" if bad == "incomplete" else "completed", "output": output,
                "refusal": {"type": "refusal"} if bad == "refusal" else None,
                "usage": {"input_tokens": 100, "output_tokens": 20}}
    a.call_model = respond
    if bad == "cancel":
        with pytest.raises(mod.Cancelled):
            a.compact_context()
    else:
        assert not a.compact_context()
    assert a.items == original and transcript(a.h) == original
    assert a.cfg is original_cfg and a.prompt == original_prompt
    assert a.meta["last_context_tokens"] == 5000
    assert a.request_ends == [1, 2]
    assert not a._compacting
    assert not list(a.out_dir.glob("compaction-*.json"))


def test_usage_checkpoint_rejects_edits_and_model_switches(tmp_path):
    a, _ = agent(tmp_path)
    checkpoint = {**c.usage_checkpoint(a), "tokens": 12345}
    a.meta["compaction_usage"] = checkpoint
    a.items.append(user("new request"))
    assert c.context_tokens(a) == 12345 + c.estimate(a.items[-1])
    a.items[0]["content"][0]["text"] = "edited"
    assert c.context_tokens(a) < 12345
    a.items = history()
    assert c.context_tokens(a) == 12345
    a.cfg["model"] = "other"
    assert c.context_tokens(a) < 12345


def test_concurrent_transcript_edit_wins(tmp_path):
    a, _ = agent(tmp_path)
    changed = [user("edit while the summary request runs")]
    def respond():
        (a.h / "transcript.json").write_text(json.dumps({"items": changed}))
        return {"status": "completed", "output": [say("checkpoint")]}
    a.call_model = respond
    assert not a.compact_context()
    assert a.items == changed and transcript(a.h) == changed
    assert not list(a.out_dir.glob("compaction-*.json"))


def test_runtime_stays_python39_compatible():
    for name in ("agent.py", "compaction.py"):
        path = Path(__file__).parents[1] / "src" / "freehand" / "runtime" / name
        ast.parse(path.read_text(), feature_version=(3, 9))


@pytest.mark.parametrize("error", ["maximum context length exceeded", "prompt is too long",
                                  "input token count exceeds the maximum", "exceeds the available context size"])
def test_overflow_summarizes_once_then_retries(tmp_path, error):
    a, mod = agent(tmp_path, compaction={"threshold_tokens": 500000})
    seen = []
    def respond():
        seen.append(a._compacting)
        if len(seen) == 1:
            raise mod.ModelError(400, error)
        return {"status": "completed", "output": [say("checkpoint" if a._compacting else "finished")],
                "usage": {"input_tokens": 100, "output_tokens": 20}}
    a.call_model = respond
    assert a.run_turn(interactive=True) == ("replied", "finished")
    assert seen == [False, True, False]


def test_overflow_recovery_is_bounded_even_when_new_context_is_still_too_large(tmp_path):
    a, mod = agent(tmp_path, compaction={"threshold_tokens": 500000})
    seen = []
    def respond():
        seen.append(a._compacting)
        if not a._compacting:
            raise mod.ModelError(400, "prompt is too long")
        return {"status": "completed", "output": [say("checkpoint")]}
    a.call_model = respond
    assert a.run_turn(interactive=True)[0] == "context_full"
    assert seen == [False, True, False]
    assert c.text(a.items[0]["content"]).startswith(c.PREFIX)


def test_no_summary_for_rate_limit_or_unsplittable_history(tmp_path):
    a, mod = agent(tmp_path, compaction={"threshold_tokens": 500000})
    assert not c.overflow(mod.ModelError(429, "rate limit: input token count exceeds the maximum"))
    assert c.prepare([user("x" * 10000)], 200) is None
    unfinished = [user("old"), call("bash", 1, command="long task")]
    assert c.prepare(unfinished, 0) is None
    a.cfg["compaction"]["enabled"] = False
    a.items = [user("x" * 10000)]
    def respond():
        assert not a._compacting
        raise mod.ModelError(400, "prompt is too long")
    a.call_model = respond
    assert a.run_turn(interactive=True)[0] == "context_full"
    assert not list(a.out_dir.glob("compaction-*.json"))


def test_exact_threshold_does_not_trigger_and_config_survives_restart(tmp_path):
    a, mod = agent(tmp_path)
    a.cfg["compaction"]["threshold_tokens"] = c.context_tokens(a)
    assert not a.compact_context()
    a.meta["compaction_usage"] = {**c.usage_checkpoint(a), "tokens": 7777}
    a.save_meta()
    resumed = mod.Agent(a.h)
    assert resumed.start()
    assert c.context_tokens(resumed) == 7777


def test_queued_user_text_is_not_consumed_by_summary(tmp_path):
    a, _ = agent(tmp_path)
    def respond():
        assert a._summary_request.cfg["mid_turn_steering"] == "off"
        assert not a._summary_request.tools
        a.queue_message("a follow-up while summarizing")
        return {"status": "completed", "output": [say("checkpoint")]}
    a.call_model = respond
    assert a.compact_context()
    assert a.take_inbox() == ["a follow-up while summarizing"]


def test_summary_cost_can_stop_the_main_request(tmp_path):
    server = FakeResponses([[say("checkpoint")]])
    try:
        a, _ = agent(tmp_path, server.url, max_cost_usd=0.00001)
        assert a.run_turn(interactive=True)[0] == "stopped_max_cost"
        assert len(server.requests) == 1 and a.meta["model_calls"] == 1
    finally:
        server.close()


def test_summary_request_isolated_from_live_context_but_cancel_reaches_transport(tmp_path):
    a, _ = agent(tmp_path)
    original, original_cfg, original_prompt = a.items, a.cfg, a.prompt
    def respond():
        req = a._summary_request
        assert a.items is original and a.cfg is original_cfg and a.prompt == original_prompt
        assert req.items != original and req.prompt == c.SYSTEM and req.tools == []
        sentinel = object()
        req._resp = sentinel
        assert a._resp is sentinel
        req._resp = None
        req.request_ends.append(1)
        assert a.request_ends == []
        return {"status": "completed", "output": [say("checkpoint")]}
    a.call_model = respond
    assert a.compact_context()
    assert a._summary_request is None


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.ANTHROPIC])
def test_parallel_tool_calls_cannot_be_cut_between_results(provider):
    native = providers.convert([user("old user " + "x" * 12000), say("old answer"), user("new task"),
                                call("bash", 1, command="first"), call("bash", 2, command="second"),
                                {"type": "function_call_output", "call_id": "call_bash_1", "output": "a" * 4000},
                                {"type": "function_call_output", "call_id": "call_bash_2", "output": "b" * 1200}],
                               providers.RESPONSES, provider)
    result = c.prepare(native, 200)
    assert result is not None
    retained = c.serialize(result["kept"], providers.get(provider))
    assert "first" in retained and "second" in retained
    assert "a" * 2000 in retained and "b" * 1200 in retained
    assert not providers.get(provider).open_calls(result["kept"])


def test_compaction_notifications_survive_history_and_html_export(tmp_path):
    from freehand import control, export, ui
    server = FakeResponses([[say("checkpoint")], [say("finished")]])
    try:
        a, _ = agent(tmp_path, server.url)
        assert a.run_turn(interactive=True)[0] == "replied"
        messages = control.history(a.h)
        event = next(e for e in messages if e.get("type") == "compaction")
        assert event["note"] == "Context compacted · 1,001 tokens"
        assert event["note"] in export.export_html(a.h)
        assert ui.compaction_note({"error": "summary failed"}) == "Context compaction skipped: summary failed"
    finally:
        server.close()


def test_headless_events_and_main_request_baseline_follow_compaction(tmp_path):
    import io
    from freehand.ui import JsonEvents
    server = FakeResponses([[say("checkpoint")], [say("finished")]])
    try:
        a, _ = agent(tmp_path, server.url)
        output = io.StringIO()
        observer = JsonEvents(output)
        starts = []
        def observe(kind, data):
            observer(kind, data)
            if kind == "model_call":
                starts.append(copy.deepcopy(a.items))
        a.observer = observe
        assert a.run_turn(interactive=True)[0] == "replied"
        events = [json.loads(line) for line in output.getvalue().splitlines()]
        kinds = [e["type"] for e in events]
        assert kinds.index("compaction_start") < kinds.index("model_call") < kinds.index("compaction")
        compacted = events[kinds.index("compaction")]
        assert compacted["tokens_after"] == 1001 and "archive" not in compacted
        estimate = compacted["estimated_tokens_after"]
        assert f"estimated context {estimate:,} tokens" in c.text(starts[0][-1]["content"])
        assert "last request context 1,001 tokens" in a.status_line()
        assert len(starts) == 1 and c.text(starts[0][0]["content"]).startswith(c.PREFIX)
        assert "checkpoint" not in str([e for e in events if e["type"] in ("text", "reasoning")])
    finally:
        server.close()


def summarizing(a):
    seen = []
    def respond():
        seen.append(a._compacting)
        return {"status": "completed", "output": [say("checkpoint" if a._compacting else "finished")],
                "usage": {"input_tokens": 100, "output_tokens": 20}}
    a.call_model = respond
    return seen


def test_with_summaries_off_a_fallback_waits_for_the_window_edge(tmp_path):
    # A start point chosen for opted-in compaction does not apply to the fallback.
    a, _ = agent(tmp_path, compaction={"enabled": False, "threshold_tokens": 1000, "reserve_tokens": 1000})
    seen = summarizing(a)
    before = c.context_tokens(a)
    a.cfg["context_window"] = before + 1000
    assert not a.compact_context() and seen == []
    a.cfg["context_window"] = before + 999
    assert a.compact_context() and seen == [True]
    assert c.text(a.items[0]["content"]).startswith(c.PREFIX)
    event = [e for e in map(json.loads, (a.log_dir / "journal.jsonl").read_text().splitlines())
             if e["kind"] == "compaction"][-1]
    assert event["reason"] == "fallback" and event["fallback"] is True
    from freehand import ui
    assert ui.compaction_note(event) == "Context nearly full, compacted as a fallback"


def test_fallback_needs_a_known_window_before_the_overflow(tmp_path):
    a, _ = agent(tmp_path, compaction={"enabled": False, "threshold_tokens": 1000})
    seen = summarizing(a)
    a.cfg.pop("context_window", None)
    assert not a.compact_context() and seen == []


def test_fallback_summarizes_once_on_overflow_then_retries(tmp_path):
    a, mod = agent(tmp_path, compaction={"enabled": False})
    seen = []
    def respond():
        seen.append(a._compacting)
        if len(seen) == 1:
            raise mod.ModelError(400, "prompt is too long")
        return {"status": "completed", "output": [say("checkpoint" if a._compacting else "finished")],
                "usage": {"input_tokens": 100, "output_tokens": 20}}
    a.call_model = respond
    assert a.run_turn(interactive=True) == ("replied", "finished")
    assert seen == [False, True, False]


@pytest.mark.parametrize("summary", [False, True])
def test_unknown_cost_blocks_the_next_request_and_survives_restart(tmp_path, summary):
    first = say("summary") if summary else call("bash", 1, command="true")
    server = FakeResponses([[first], [say("unexpected")], [say("unexpected")]])
    try:
        a, runtime = agent(tmp_path, server.url, max_cost_usd=1, pricing_per_token=None,
                           compaction={"enabled": summary})
        status, message = a.run_turn(interactive=True)
        assert status == "stopped_max_cost" and "new session" in message
        assert len(server.requests) == 1
        resumed = runtime.Agent(a.h)
        assert resumed.start()
        resumed.cfg["pricing_per_token"] = {"input": 0.00001, "output": 0.00002}
        assert resumed.run_turn()[0] == "stopped_max_cost"
        assert len(server.requests) == 1
    finally:
        server.close()


def test_unknown_cost_without_cap_allows_continuation(tmp_path):
    server = FakeResponses([[call("bash", 1, command="true")], [say("done")]])
    try:
        a, _ = agent(tmp_path, server.url, pricing_per_token=None, compaction={"enabled": False})
        assert a.run_turn() == ("done", "done")
        assert len(server.requests) == 2 and a.meta["cost_known"] is False
    finally:
        server.close()


def test_zero_budget_prevents_even_the_first_summary(tmp_path):
    server = FakeResponses([[say("unexpected")]])
    try:
        a, _ = agent(tmp_path, server.url, max_cost_usd=0)
        assert a.run_turn()[0] == "stopped_max_cost"
        assert not server.requests
    finally:
        server.close()
