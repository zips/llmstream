# llmstream

[![CI](https://github.com/zips/llmstream/actions/workflows/ci.yml/badge.svg)](https://github.com/zips/llmstream/actions/workflows/ci.yml)

Read streaming LLM responses without an SDK.

Model APIs stream answers as Server-Sent Events. Reading them by hand breaks in the same places every time: an event split across two network chunks, an emoji cut in half, `data:` spread over several lines, a tool call whose JSON arguments arrive three characters at a time. llmstream is a correct event-stream parser plus the code that puts a streamed message back together, for OpenAI-style and Anthropic-style streams. Python, standard library only.

```python
import httpx
from llmstream import events, text_deltas

with httpx.stream("POST", url, headers=headers, json={**body, "stream": True}) as response:
    for piece in text_deltas(events(response.iter_bytes())):
        print(piece, end="", flush=True)
```

## Install

```bash
pip install git+https://github.com/zips/llmstream
```

Or copy `src/llmstream.py` into your project. It has no dependencies.

## Use

**Parse events.** Pass any iterable of chunks, bytes or text, cut anywhere.

```python
from llmstream import events

for event in events(response.iter_bytes()):
    if event.done:            # the "[DONE]" marker
        break
    chunk = event.json()      # event.data, event.event, event.id and event.retry are there too
```

**Assemble the whole reply.**

```python
from llmstream import collect

reply = collect(events(response.iter_bytes()))
reply.text            # "The weather in Paris is..."
reply.tool_calls      # [ToolCall(id="call_a", name="get_weather", arguments='{"city": "Paris"}')]
reply.tool_calls[0].json()   # {"city": "Paris"}
reply.finish_reason   # "stop", "tool_calls", "end_turn", "tool_use", ...
reply.usage           # token counts, when the provider sends them
reply.thinking        # reasoning text, when the provider streams it
```

**Print as it arrives and keep the result.**

```python
from llmstream import Collector

collector = Collector()
for event in events(response.iter_bytes()):
    print(collector.add(event), end="", flush=True)   # add() returns the new text
reply = collector.reply
```

**Async.** `aevents` and `acollect` do the same for async streams:

```python
reply = await acollect(aevents(response.aiter_bytes()))
```

**Errors mid-stream.** Providers can send an error after the answer has started. `collect` raises `StreamError`; the text received so far is on `error.reply`. Pass `strict=False` to get the partial reply back with `reply.error` set.

**Inspect a recorded stream** from a shell:

```console
$ curl -sN https://api.example.com/v1/chat/completions -d @body.json -H "Authorization: Bearer $KEY" > stream.txt
$ llmstream stream.txt            # the assembled text
$ llmstream --json stream.txt     # text, tool calls, finish reason, usage
$ llmstream --events stream.txt   # one event per line
```

## What it gets right

- Events, UTF-8 characters and CRLF line breaks split across chunks. The tests cut one stream at 300 random sets of positions and one byte at a time, and require identical output.
- All three line endings (LF, CRLF, CR), multi-line `data`, comments and keep-alives, `event`, `id` and `retry` fields, a leading byte order mark.
- Parallel tool calls, assembled by index, in both stream formats.
- An unfinished event at the end of a dropped connection is discarded, as the standard requires, not handed to you half-complete.

## Formats

| Format | What is read |
| --- | --- |
| OpenAI-style chat completions, and servers that copy it | `choices[0].delta.content`, `tool_calls`, `reasoning_content` or `reasoning`, `finish_reason`, `usage`, `model` |
| Anthropic-style messages | text, thinking and tool-use blocks, `stop_reason`, usage, `error` events |

The format is detected per event, so you do not have to say which one you are reading.

## Limits

- It reads streams; it does not make the HTTP request. Use `httpx`, `requests`, `aiohttp` or `urllib` for that.
- With several choices in one response (`n` above 1), only the first is assembled.
- Other event formats are parsed as events, but not assembled into a reply. Read `event.json()` yourself for those.
- It does not reconnect. If the connection drops, you decide whether to retry.

## Develop

```bash
pip install -e ".[dev]"
pytest
```

MIT licensed.
