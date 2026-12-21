"""Read-only measurements of summary requests and the context rebuilt after them."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Iterator

from freehand.runtime import calltrace, compaction


Record = dict[str, Any]


def _lines(trace: calltrace.Reader, hashes: list[str]) -> Iterator[str]:
    # Compare only text that reached the model, not full output files, commands, reasoning or retained user input.
    for key in hashes:
        item = trace.blobs[key]
        if item.get("type") == "function_call_output":
            outputs = [item.get("output")]
        elif item.get("role") == "tool":
            outputs = [item.get("content")]
        elif item.get("role") == "user" and isinstance(item.get("content"), list):
            outputs = [p.get("content") for p in item["content"]
                       if isinstance(p, dict) and p.get("type") == "tool_result"]
        else:
            continue
        for output in outputs:
            for line in compaction.text(output).splitlines():
                if len(line) >= 20 and not line.startswith(("[exit ", "[killed after ")):
                    yield line


def _count(tokens: int | None) -> str:
    return f"{tokens:,}" if tokens else "?"


def _growth(trace: calltrace.Reader, edit: Record, calls: list[list[Record]],
            requests: dict[str, Record]) -> Iterator[str]:
    initial = requests.get(calls[0][0]["request_id"])
    if not initial:
        return
    base = previous = initial["list"]
    removed = set(_lines(trace, edit["removed"]))
    fresh = 0
    for i, segments in enumerate(calls):
        first = segments[0]
        request = requests.get(first["request_id"])
        # Compare accepted requests, not their deltas from a possibly failed attempt or an intervening summary.
        if not request or request["list"][:len(previous)] != previous:
            break
        previous = request["list"]
        fresh += sum(max(0, c["input_tokens"] - c["cached_tokens"]) for c in segments)
        if i not in (5, 10):
            continue
        total = repeated = 0
        for line in _lines(trace, request["list"][len(base):]):
            total += len(line)
            if line in removed:
                repeated += len(line)
        overlap = f"{repeated / total:.1%}" if total else "n/a"
        yield (f"  +{i}: {_count(first.get('input_tokens'))} context · {fresh:,} uncached since resume · "
               f"{overlap} repeated tool text")


def _native(trace: calltrace.Reader, attempts: list[Record], prev: Record | None) -> str:
    req = attempts[-1]
    prefix = "unknown"
    if prev:
        same = prev["frame"] == req["frame"] and req["list"][:len(prev["list"])] == prev["list"]
        prefix = "intact" if same else "changed"
    reports = [r for q in attempts for r in trace.responses.get(q["n"], [])
               if "input_transformations" in r]
    removed = [x for r in reports for x in r["input_transformations"]
               if x.get("type") == "reasoning" and x.get("action") == "removed" and x.get("id")]
    count = str(len({x["id"] for x in removed})) if reports else "unreported"
    if removed:
        mismatches = {x["id"] for x in removed if x.get("reason") == "prefix_mismatch"}
        count += f" ({len(mismatches)} prefix_mismatch)"
    return f"  recorded prefix: {prefix} · reasoning removals: {count}"


def report(trace: calltrace.Reader, journal: Iterable[Record]) -> Iterator[str]:
    starts, ends, resumed = {}, {}, {}
    reverted = set()
    summaries = defaultdict(list)
    calls: list[list[Record]] = []
    for event in journal:
        kind, change = event.get("kind"), event.get("change_id")
        if kind == "compaction_start" and change:
            starts[change] = event
        elif kind in ("compaction", "compaction_failed", "compaction_cancelled") and change:
            ends[change] = event
        elif kind == "transcript_revert":
            reverted.update(event.get("changes", []))
        elif kind == "model_call" and event.get("purpose") == "compaction":
            summaries[change].append(event)
        elif kind == "model_call" and event.get("request_id"):
            # A steered request can bill more than one segment but advances the conversation only once.
            if not calls or calls[-1][0]["request_id"] != event["request_id"]:
                calls.append([])
            calls[-1].append(event)
            for key in event.get("after_changes", []):
                resumed.setdefault(key, len(calls) - 1)

    if not starts:
        yield "No linked compaction events."
        return
    requests = {r["request_id"]: r for r in trace.requests.values() if r.get("request_id")}
    attempts = defaultdict(list)
    for request in requests.values():
        if request.get("purpose") == "compaction" and request.get("change_id"):
            attempts[request["change_id"]].append(request)
    edits = {e["change_id"]: e for e in trace.edits if e.get("change_id")}
    for key, start in starts.items():
        end = ends.get(key, {})
        state = {"compaction_failed": "failed", "compaction_cancelled": "cancelled",
                 "compaction": "awaiting continuation"}.get(end.get("kind"), "unfinished")
        index = resumed.get(key)
        if key in reverted:
            state = "reverted"
        elif index is not None:
            state = "continued"
        yield f"turn {start['turn']} · {start['method']} · {state}"
        elapsed = f"{end['ts'] - start['ts']:.1f}s" if end else "?"
        billed = summaries[key]
        inp = sum(c["input_tokens"] for c in billed)
        cached = sum(c["cached_tokens"] for c in billed)
        out = sum(c["output_tokens"] for c in billed)
        yield (f"  summary: {elapsed} · attempts: {len(attempts[key])} · {cached:,} cached · "
               f"{inp - cached:,} uncached · {out:,} output")
        if start["method"] == "native_compaction" and attempts[key]:
            yield _native(trace, attempts[key], requests.get(start.get("previous_request_id")))
            if "retained_users" in end:
                yield f"  retained: {end['retained_users']} user messages · {end.get('retained_calls', 0)} tool calls"
        if state == "continued":
            before = _count(start.get("previous_input_tokens"))
            after = _count(calls[index][0].get("input_tokens"))
            yield f"  context: {before} → {after}"
            if key in edits:
                yield from _growth(trace, edits[key], calls[index:index + 11], requests)
