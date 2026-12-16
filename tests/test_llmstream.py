import asyncio
import io
import json
import random

import pytest

import llmstream
from llmstream import Collector, Event, Parser, StreamError, collect, events, text_deltas

E_ACUTE = chr(233)
ROCKET = chr(0x1F680)


def sse(*payloads, done=False):
    """Build an OpenAI-style stream from JSON payloads."""
    out = "".join(f"data: {json.dumps(p)}\n\n" for p in payloads)
    return out + ("data: [DONE]\n\n" if done else "")


def delta(**fields):
    return {"choices": [{"index": 0, "delta": fields}]}


# The event-stream parser


def test_basic_events_and_fields():
    stream = "event: ping\ndata: one\nid: 7\nretry: 1500\n\ndata: two\n\n"
    first, second = list(events([stream]))
    assert first == Event(data="one", event="ping", id="7", retry=1500)
    assert second == Event(data="two", event="message", id="7", retry=1500), "the id persists; the event name resets"


def test_multiple_data_lines_join_with_newlines():
    (event,) = events(["data: line one\ndata: line two\ndata:\ndata: line four\n\n"])
    assert event.data == "line one\nline two\n\nline four"


def test_only_one_leading_space_is_removed():
    found = list(events(["data:no space\n\ndata:  two spaces\n\ndata\n\ndata: a: b\n\n"]))
    assert [e.data for e in found] == ["no space", " two spaces", "", "a: b"]


def test_comments_unknown_fields_and_empty_events_are_skipped():
    stream = ": keep-alive\n\n: another\nunknown: x\n\nevent: lonely\n\ndata: real\n\n"
    found = list(events([stream]))
    assert [(e.event, e.data) for e in found] == [("message", "real")], "an event with no data is not dispatched"


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"])
def test_every_line_ending(ending):
    stream = f"event: a{ending}data: one{ending}{ending}data: two{ending}{ending}"
    assert [(e.event, e.data) for e in events([stream])] == [("a", "one"), ("message", "two")]


def test_crlf_split_between_chunks_is_one_line_break():
    found = list(events(["data: one\r", "\ndata: two\r", "\n\r", "\n"]))
    assert [e.data for e in found] == ["one\ntwo"]


def test_bad_retry_and_null_id_are_ignored():
    (event,) = events(["retry: soon\nid: a\0b\ndata: x\n\n"])
    assert event.retry is None and event.id is None


def test_leading_byte_order_mark_is_dropped():
    (event,) = events([b"\xef\xbb\xbfdata: x\n\n"])
    assert event.data == "x"


def test_unfinished_final_event_is_dropped():
    parser = Parser()
    assert parser.feed("data: complete\n\ndata: cut off") == [Event(data="complete")]
    assert parser.close() == []


def test_any_split_of_the_bytes_gives_the_same_events():
    text = f"event: start\ndata: caf{E_ACUTE} {ROCKET}\r\n\r\n: comment\ndata: a\ndata: b\r\rdata: [DONE]\n\n"
    raw = text.encode("utf-8")
    expected = list(events([raw]))
    assert [e.data for e in expected] == [f"caf{E_ACUTE} {ROCKET}", "a\nb", "[DONE]"]
    assert list(events([bytes([b]) for b in raw])) == expected, "one byte at a time"
    rng = random.Random(7)
    for _ in range(300):
        cuts = sorted(rng.sample(range(1, len(raw)), rng.randint(1, 8)))
        pieces = [raw[a:b] for a, b in zip([0] + cuts, cuts + [len(raw)])]
        assert list(events(pieces)) == expected
    assert list(events(list(text))) == expected, "text chunks work too"


def test_event_helpers():
    assert Event("[DONE]").done and Event(" [DONE] ").done and not Event("{}").done
    assert Event('{"a": 1}').json() == {"a": 1}


def test_async_events_and_collect():
    async def chunks():
        for piece in (sse(delta(content="Hel")), sse(delta(content="lo"), done=True)):
            yield piece.encode()

    async def run():
        found = [e async for e in llmstream.aevents(chunks())]
        reply = await llmstream.acollect(llmstream.aevents(chunks()))
        return found, reply

    found, reply = asyncio.run(run())
    assert len(found) == 3 and found[-1].done and reply.text == "Hello"


# Putting OpenAI-style replies together


def test_openai_text_reply():
    stream = sse(
        {"model": "m-1", "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
        delta(content="Hello"),
        delta(content=", world"),
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 3}},
        done=True,
    )
    reply = collect(events([stream]))
    assert reply.text == "Hello, world" and reply.finish_reason == "stop" and reply.model == "m-1"
    assert reply.usage == {"prompt_tokens": 9, "completion_tokens": 3} and reply.tool_calls == []
    assert list(text_deltas(events([stream]))) == ["Hello", ", world"]


def test_openai_parallel_tool_calls_are_assembled_by_index():
    def call(index, **fields):
        return delta(tool_calls=[{"index": index, **fields}])

    stream = sse(
        call(0, id="call_a", type="function", function={"name": "get_weather", "arguments": ""}),
        call(0, function={"arguments": '{"city": "Par'}),
        call(1, id="call_b", type="function", function={"name": "get_time", "arguments": ""}),
        call(0, function={"arguments": 'is"}'}),
        call(1, function={"arguments": '{"zone": "CET"}'}),
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        done=True,
    )
    reply = collect(events([stream]))
    assert [(c.id, c.name, c.json()) for c in reply.tool_calls] == [
        ("call_a", "get_weather", {"city": "Paris"}),
        ("call_b", "get_time", {"zone": "CET"}),
    ]
    assert reply.text == "" and reply.finish_reason == "tool_calls"


def test_openai_reasoning_null_content_and_extra_choices():
    stream = sse(
        delta(reasoning_content="Let me think. "),
        delta(reasoning="Done."),
        delta(content=None),
        {"choices": [{"index": 0, "delta": {"content": "A"}}, {"index": 1, "delta": {"content": "ignored"}}]},
        {"choices": None},
    )
    reply = collect(events([stream]))
    assert reply.thinking == "Let me think. Done." and reply.text == "A"


def test_tool_call_without_arguments_is_an_empty_object():
    assert llmstream.ToolCall(name="ping").json() == {}


# Putting Anthropic-style replies together


def anthropic(*payloads):
    return "".join(f"event: {p['type']}\ndata: {json.dumps(p)}\n\n" for p in payloads)


def test_anthropic_text_thinking_and_tool_use():
    stream = anthropic(
        {"type": "message_start", "message": {"model": "c-1", "usage": {"input_tokens": 25, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Check the weather."}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "abc"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "ping"},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Let me "}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "look."}},
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": ""}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"city": '}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '"Paris"}'}},
        {"type": "content_block_stop", "index": 2},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 41}},
        {"type": "message_stop"},
    )
    reply = collect(events([stream]))
    assert reply.text == "Let me look." and reply.thinking == "Check the weather."
    assert [(c.id, c.name, c.json()) for c in reply.tool_calls] == [("toolu_1", "get_weather", {"city": "Paris"})]
    assert reply.finish_reason == "tool_use" and reply.model == "c-1"
    assert reply.usage == {"input_tokens": 25, "output_tokens": 41}
    assert list(text_deltas(events([stream]))) == ["Let me ", "look."]


def test_errors_mid_stream_keep_the_partial_reply():
    for stream in (
        anthropic(
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Half an ans"}},
            {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "never read"}},
        ),
        sse(delta(content="Half an ans"), {"error": {"message": "Overloaded", "code": 503}}),
    ):
        with pytest.raises(StreamError, match="Overloaded") as caught:
            collect(events([stream]))
        assert caught.value.reply.text == "Half an ans" and caught.value.error["message"] == "Overloaded"
        assert collect(events([stream]), strict=False).error["message"] == "Overloaded"
        with pytest.raises(StreamError):
            list(text_deltas(events([stream])))


def test_collector_takes_events_dicts_and_strings():
    collector = Collector()
    assert collector.add(Event(json.dumps(delta(content="a")))) == "a"
    assert collector.add(delta(content="b")) == "b"
    assert collector.add(json.dumps(delta(content="c"))) == "c"
    assert collector.add("[DONE]") == "" and collector.add(Event("")) == "" and collector.add("[1, 2]") == ""
    assert collector.reply.text == "abc"


# The command


def test_command(tmp_path, capsys, monkeypatch):
    path = tmp_path / "stream.txt"
    path.write_text(sse(delta(content="Hello"), delta(content=" there"), {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}, done=True))
    assert llmstream.main([str(path)]) == 0
    assert capsys.readouterr().out == "Hello there\n"

    assert llmstream.main(["--json", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["finish_reason"] == "stop"

    assert llmstream.main(["--events", str(path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 4 and json.loads(lines[-1]) == {"event": "message", "data": "[DONE]"}

    class Stdin:
        buffer = io.BytesIO(b'data: {"choices":[{"delta":{"content":"no final blank line"}}]}')

    monkeypatch.setattr("sys.stdin", Stdin)
    assert llmstream.main([]) == 0
    assert capsys.readouterr().out == "no final blank line\n"

    path.write_text(sse(delta(content="Hi"), {"error": {"message": "boom"}}))
    assert llmstream.main([str(path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == "Hi\n" and "boom" in captured.err

    path.write_text("data: not json\n\n")
    assert llmstream.main([str(path)]) == 1 and "not JSON" in capsys.readouterr().err
    assert llmstream.main([str(tmp_path / "missing")]) == 1
    assert llmstream.main(["--nope"]) == 2 and llmstream.main(["a", "b"]) == 2
    assert llmstream.main(["--help"]) == 0
