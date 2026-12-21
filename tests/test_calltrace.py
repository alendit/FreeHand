"""The call trace: every request rebuilt byte for byte, every attempt's outcome, and what each context edit cut."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler

from fakes import load_runtime, make_session, say, send_json, send_sse, stream_events
from freehand.runtime import calltrace
from test_runtime import serve


def reply(k, output):
    return {"id": f"resp{k}", "status": "completed", "model": "fake",
            "output": [{"type": "reasoning", "id": f"rs{k}", "summary": [], "encrypted_content": f"enc{k}"}] + output,
            "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 10,
                      "output_tokens_details": {"reasoning_tokens": 5}}}


def test_requests_are_rebuilt_exactly_failures_kept_and_edits_name_what_they_cut(tmp_path):
    sent: list[bytes] = []
    edit = ("python3 -c \"import json,sys; p=sys.argv[1]; d=json.load(open(p)); d['items']=d['items'][:1]; "
            "json.dump(d, open(p, 'w'))\" ")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            sent.append(self.rfile.read(int(self.headers["Content-Length"])))
            k = len(sent)
            if k == 1:
                return send_json(self, 503, {"error": {"message": "overloaded, try again"}})
            if k in (2, 3):                                    # look around, then cut the transcript to its first item
                cmd = "echo hello" if k == 2 else edit + str(h / "transcript.json")
                out = [{"type": "function_call", "id": f"fc{k}", "call_id": f"c{k}", "name": "bash",
                        "arguments": json.dumps({"command": cmd})}]
            else:
                out = [say("done " + "很长" * 3000)]
            send_sse(self, stream_events(reply(k, out)))

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url)
        mod = load_runtime(h)
        mod.RETRY_DELAY_S = 0.01
        assert mod.Agent(h).run() == 0
    finally:
        server.shutdown()
        server.server_close()

    assert not [p for p in h.rglob("*.jsonl") if p.name in ("blobs.jsonl", "requests.jsonl")]   # not where the model looks
    r = calltrace.Reader(calltrace.trace_dir(h))
    assert sorted(r.requests) == [1, 2, 3, 4] and len(sent) == 4
    for n in r.requests:                                       # exactly the bytes that went over the wire
        assert r.check(n) and json.dumps(r.body(n)).encode() == sent[n - 1]
    first = r.responses[1][0]
    assert not first["ok"] and first["status"] == 503 and "overloaded" in first["error"]
    assert r.requests[2]["keep"] == r.requests[2]["items"] and r.requests[2]["add"] == []   # the retry: same list
    assert r.output(4)[1]["content"][0]["text"] == "done " + "很长" * 3000      # nothing cut
    journal = [json.loads(line) for line in (h / "log" / "journal.jsonl").read_text().splitlines()]
    (ed,) = r.edits
    assert ed["after"] == r.requests[4]["list"][:1] and len(ed["removed"]) > 3 and not ed["added"]
    assert all(x in r.blobs for x in ed["removed"])                                         # what was cut is kept
    assert next(e for e in journal if e["kind"] == "model_call")["request"] == 2
    assert ed["method"] == "transcript_edit" and ed["context_strategy"] == "file_edit"
    assert ed["previous_request_id"] == r.requests[3]["request_id"]
    assert r.requests[4]["after_changes"] == [ed["change_id"]]
    assert next(e for e in journal if e["kind"] == "transcript_edit")["change_id"] == ed["change_id"]


def test_transformations_and_request_ids_across_writers_and_resume(tmp_path):
    h = make_session(tmp_path, "http://unused.invalid", auth="chatgpt")
    mod = load_runtime(h)
    # Old sessions keep their own prompt even with a ChatGPT sign-in.
    (h / "prompt.md").write_text(mod.FILE_CONTEXT)
    entry = {"type": "reasoning", "action": "removed", "reason": "prefix_mismatch", "id": "rs1"}
    reports = iter([{}, {"input_transformations": []},
                    {"input_transformations": [dict(entry, extra="private")]}, {"input_transformations": [entry]}])

    def send(agent, token, kind):
        agent.sending(agent.provider.body(agent, True), "input")
        return {**reply(agent._req, [say("done")]), **next(reports)}

    def client():
        a = mod.Agent(h)
        a.start()
        a.credentials = lambda force_refresh=False: (None, "chatgpt")
        a.provider.send = send
        return a

    web, term = client(), client()
    for agent in (web, term, web):
        agent.submit("test")
    client().submit("resumed")
    r = calltrace.Reader(calltrace.trace_dir(h))
    assert list(r.requests) == [1, 2, 3, 4] and all(r.check(n) for n in r.requests)
    assert {q["context_strategy"] for q in r.requests.values()} == {"file_edit"}
    assert len({q["request_id"] for q in r.requests.values()}) == 4
    assert "input_transformations" not in r.responses[1][0]
    assert r.responses[2][0]["input_transformations"] == []
    assert r.responses[3][0]["input_transformations"] == [entry]
    assert r.responses[3][0]["new_reasoning_removals"] == 1
    assert r.responses[4][0]["new_reasoning_removals"] == 0
    assert r.responses[4][0]["repeat_reasoning_removals"] == 1
    journal = [json.loads(line) for line in (h / "log" / "journal.jsonl").read_text().splitlines()]
    assert [e["status"] for e in journal if e["kind"] == "turn_result"] == ["replied"] * 4
    assert "private" not in str(journal)
    for e in journal:
        if e["kind"] in ("model_call", "input_transformations"):
            n = e["request"]
            assert r.requests[n]["request_id"] == e["request_id"] == r.responses[n][0]["request_id"]


def test_the_trace_command_lists_rebuilds_and_verifies(tmp_path, monkeypatch, capsys):
    from freehand import cli, session
    from freehand.runtime.agent import Agent
    from fakes import FakeResponses, call
    srv = FakeResponses([[call("bash", 1, command="echo hi")], [say("ok")]])
    try:
        session.save_setting("api_base", srv.url)
        d = session.create(tmp_path, interactive=True)
        a = Agent(d)
        a.start()
        a.submit("say hi")
    finally:
        srv.close()
    assert cli.main(["trace", d.name]) == 0
    out = capsys.readouterr().out
    assert "2 requests (0 failed)" in out and "ok · 1,000 in" in out
    assert calltrace.trace_dir(d) == session.sessions_dir().parent / "trace" / d.name and not (d / "log" / "trace").exists()
    assert cli.main(["trace", d.name, "--verify"]) == 0 and "2 of 2 requests rebuild exactly" in capsys.readouterr().out
    assert cli.main(["trace", d.name, "--request", "2"]) == 0
    assert json.loads(capsys.readouterr().out) == srv.requests[1]


def test_trace_compactions_measures_recovery_not_retries_or_replayed_prefix(tmp_path, capsys):
    from freehand import cli, session
    d = session.create(tmp_path, interactive=True)
    t = calltrace.Trace(calltrace.trace_dir(d))
    common = "repeated line not for display"
    old = [{"type": "function_call_output", "output": common}]
    t.request({"input": old}, "input", 1, request_id="first")
    change = dict(change_id="a", method="native_compaction", previous_request_id="first", previous_input_tokens=8000)
    journal = [dict(kind="compaction_start", ts=1, turn=1, **change)]
    for i in range(2):
        n = t.request({"input": old + [{"type": "compaction_trigger"}]}, "input", 1, request_id=f"s{i}",
                      purpose="compaction", **change)
        if not i:
            t.response(n, False, status=503)
    t.response(n, True, input_transformations=[dict(id="rs1", type="reasoning", action="removed",
                                                    reason="prefix_mismatch")])
    journal.append(dict(kind="model_call", purpose="compaction", change_id="a", request_id="s1",
                        input_tokens=8100, cached_tokens=7000, output_tokens=250))
    base = [{"type": "compaction", "encrypted_content": "never display"}]
    t.edit(1, "compaction", old, base, **change)
    journal.append(dict(kind="compaction", ts=6, retained_users=0, retained_calls=0, **change))
    items = list(base)
    for i in range(11):
        if i in (3, 8):
            items.append({"type": "function_call_output", "output": common if i == 3 else "X" * len(common)})
        if i == 3:
            t.response(t.request({"input": items}, "input", 5, request_id="retry"), False, status=503)
        req = f"next{i}"
        t.request({"input": items}, "input", i + 2, request_id=req)
        call = dict(kind="model_call", request_id=req, input_tokens=300 + i, cached_tokens=290 + i,
                    after_changes=[] if i else ["a"])
        journal.append(call)
        if i == 0:
            journal.append(dict(call, input_tokens=500, cached_tokens=480))  # billed continuation of the same request
    (d / "log").mkdir(exist_ok=True)
    (d / "log" / "journal.jsonl").write_text("\n".join(map(json.dumps, journal)))
    assert cli.main(["trace", d.name, "--compactions"]) == 0
    out = capsys.readouterr().out
    assert "summary: 5.0s · attempts: 2 · 7,000 cached · 1,100 uncached · 250 output" in out
    assert "recorded prefix: intact · reasoning removals: 1 (1 prefix_mismatch)" in out
    assert "context: 8,000 → 300" in out
    assert "+5: 305 context · 80 uncached since resume · 100.0% repeated tool text" in out
    assert "+10: 310 context · 130 uncached since resume · 50.0% repeated tool text" in out
    assert common not in out and "never display" not in out


def test_trace_compactions_skips_reverted_failed_and_replaced_windows(tmp_path):
    from freehand.compaction_report import report
    t = calltrace.Trace(tmp_path)
    t.request({"input": [], "instructions": "original"}, "input", 1, request_id="first")
    journal = []
    for i, status in enumerate(("compaction_failed", "compaction_cancelled", "compaction", "compaction")):
        key = str(i)
        event = dict(turn=i, change_id=key, method="native_compaction", previous_request_id="first")
        journal.append(dict(kind="compaction_start", ts=1, **event))
        t.request({"input": [], "instructions": "different"}, "input", request_id=key, purpose="compaction", **event)
        journal.append(dict(kind=status, ts=2, **event))
    journal.append(dict(kind="transcript_revert", changes=["2"]))
    t.edit(3, "compaction", [], [], change_id="3")
    for i in range(7):
        req = f"next{i}"
        t.request({"input": [{"type": "compaction", "encrypted_content": str(i // 4)}]}, "input", i + 4,
                  request_id=req)
        journal.append(dict(kind="model_call", request_id=req, input_tokens=123, cached_tokens=10,
                            after_changes=["3"] if i == 0 else []))
    out = "\n".join(report(calltrace.Reader(tmp_path), journal))
    assert "failed" in out and "cancelled" in out and "reverted" in out
    assert "recorded prefix: changed · reasoning removals: unreported" in out
    assert out.count("context:") == 1 and "? → 123" in out and "+5" not in out


def test_removing_a_session_removes_its_trace(tmp_path):
    from freehand import cli, session
    d = session.create(tmp_path, interactive=True)
    calltrace.Trace(calltrace.trace_dir(d)).put({"x": 1})
    assert cli.main(["sessions", "rm", d.name, "-y"]) == 0
    assert not d.exists() and not calltrace.trace_dir(d).exists()


def test_removing_a_session_that_is_running_elsewhere_is_refused(tmp_path, capsys):
    from freehand import cli, session
    from freehand.runtime.agent import Agent
    d = session.create(tmp_path, interactive=True)
    trace = calltrace.trace_dir(d)
    calltrace.Trace(trace).put({"x": 1})
    with Agent(d)._session_lock():
        assert cli.main(["sessions", "rm", d.name, "-y"]) == 1
        assert "working in that session" in capsys.readouterr().err
        assert d.is_dir() and trace.is_dir()
    assert cli.main(["sessions", "rm", d.name, "-y"]) == 0
    assert not d.exists() and not trace.exists()


def test_removing_a_session_without_confirmation_keeps_it(tmp_path, monkeypatch, capsys):
    import io
    from freehand import cli, session
    d = session.create(tmp_path, interactive=True)
    monkeypatch.setattr("sys.stdin", io.StringIO())
    assert cli.main(["sessions", "rm", d.name]) == 1
    assert "nothing was deleted" in capsys.readouterr().err
    assert d.is_dir()
