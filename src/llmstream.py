"""llmstream: read streaming LLM responses without an SDK.

Model APIs stream their answers as Server-Sent Events. Reading them by hand
goes wrong in the same places every time: an event split across two network
chunks, a multi-byte character cut in half, ``data:`` spread over several
lines, a tool call whose JSON arguments arrive a few characters at a time.

    from llmstream import events, collect

    for event in events(response.iter_bytes()):      # any iterable of bytes or str
        print(event.data)

    reply = collect(events(response.iter_bytes()))   # the assembled message
    reply.text, reply.tool_calls, reply.finish_reason, reply.usage

Works with OpenAI-style streams (chat completions and compatible servers) and
Anthropic-style streams (messages). Standard library only.
"""

from __future__ import annotations

import codecs
import json
import sys
from dataclasses import dataclass, field
from typing import Any, AsyncIterable, AsyncIterator, Iterable, Iterator

__version__ = "0.1.0"


@dataclass
class Event:
    """One Server-Sent Event."""

    data: str
    event: str = "message"
    id: str | None = None
    retry: int | None = None

    @property
    def done(self) -> bool:
        """True for the ``[DONE]`` marker that ends an OpenAI-style stream."""
        return self.data.strip() == "[DONE]"

    def json(self) -> Any:
        """The data parsed as JSON."""
        return json.loads(self.data)


class Parser:
    """An incremental Server-Sent Events parser.

    Feed it chunks exactly as they arrive, bytes or text, cut anywhere.
    Each call returns the events those chunks completed.
    """

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._buffer = ""
        self._data: list[str] = []
        self._event = ""
        self._id: str | None = None
        self._retry: int | None = None
        self._started = False
        self._after_cr = False

    def feed(self, chunk: bytes | str) -> list[Event]:
        text = self._decoder.decode(chunk) if isinstance(chunk, (bytes, bytearray)) else chunk
        if not self._started and text:
            self._started = True
            if text.startswith(chr(0xFEFF)):
                text = text[1:]
        if self._after_cr and text:
            self._after_cr = False
            if text.startswith("\n"):
                text = text[1:]  # the second half of a CRLF that was cut in two
        self._buffer += text
        found: list[Event] = []
        while True:
            line, rest = _take_line(self._buffer)
            if line is None:
                break
            if rest == "" and self._buffer.endswith("\r"):
                self._after_cr = True
            self._buffer = rest
            event = self._line(line)
            if event is not None:
                found.append(event)
        return found

    def close(self) -> list[Event]:
        """Call when the stream ends. An unfinished final event is dropped, as the standard requires."""
        self._buffer = ""
        self._data = []
        self._event = ""
        return []

    def _line(self, line: str) -> Event | None:
        if line == "":
            return self._dispatch()
        if line.startswith(":"):
            return None
        name, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if name == "data":
            self._data.append(value)
        elif name == "event":
            self._event = value
        elif name == "id":
            if "\0" not in value:
                self._id = value
        elif name == "retry":
            if value.isascii() and value.isdigit():
                self._retry = int(value)
        return None

    def _dispatch(self) -> Event | None:
        data, name = self._data, self._event
        self._data, self._event = [], ""
        if not data:
            return None
        return Event(data="\n".join(data), event=name or "message", id=self._id, retry=self._retry)


def _take_line(buffer: str) -> tuple[str | None, str]:
    """Split off the first complete line. Lines end with LF, CR or CRLF."""
    for index, char in enumerate(buffer):
        if char == "\n":
            return buffer[:index], buffer[index + 1 :]
        if char == "\r":
            step = 2 if buffer[index + 1 : index + 2] == "\n" else 1
            return buffer[:index], buffer[index + step :]
    return None, buffer


def events(chunks: Iterable[bytes | str]) -> Iterator[Event]:
    """Yield the events in a stream of chunks."""
    parser = Parser()
    for chunk in chunks:
        yield from parser.feed(chunk)


async def aevents(chunks: AsyncIterable[bytes | str]) -> AsyncIterator[Event]:
    """The same, for an async stream."""
    parser = Parser()
    async for chunk in chunks:
        for event in parser.feed(chunk):
            yield event


@dataclass
class ToolCall:
    id: str = ""
    name: str = ""
    arguments: str = ""

    def json(self) -> Any:
        """The arguments parsed as JSON. No arguments at all means an empty object."""
        return json.loads(self.arguments or "{}")


@dataclass
class Reply:
    """A streamed message put back together."""

    text: str = ""
    thinking: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    model: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    error: Any = None


class StreamError(Exception):
    """The provider sent an error in the middle of the stream."""

    def __init__(self, error: Any, reply: Reply) -> None:
        message = error.get("message") if isinstance(error, dict) else None
        super().__init__(message or str(error))
        self.error = error
        self.reply = reply


class Collector:
    """Assemble a reply from streamed events, one at a time.

    ``add`` returns the text that event contributed, so you can print as you go.
    """

    def __init__(self) -> None:
        self.reply = Reply()
        self._openai: dict[tuple[int, int], ToolCall] = {}
        self._blocks: dict[int, ToolCall] = {}

    def add(self, event: Event | dict[str, Any] | str) -> str:
        if isinstance(event, Event):
            if event.done or not event.data.strip():
                return ""
            payload = event.json()
        elif isinstance(event, str):
            if event.strip() in ("", "[DONE]"):
                return ""
            payload = json.loads(event)
        else:
            payload = event
        if not isinstance(payload, dict):
            return ""
        if payload.get("error") is not None and "choices" not in payload:
            self.reply.error = payload["error"]
            return ""
        if isinstance(payload.get("type"), str) and "choices" not in payload:
            return self._anthropic(payload)
        return self._openai_chunk(payload)

    # OpenAI-style: {"choices": [{"delta": {...}, "finish_reason": ...}], "usage": ...}

    def _openai_chunk(self, payload: dict[str, Any]) -> str:
        reply = self.reply
        if payload.get("model"):
            reply.model = payload["model"]
        if isinstance(payload.get("usage"), dict):
            reply.usage = payload["usage"]
        added = ""
        for choice in payload.get("choices") or []:
            if (choice.get("index") or 0) != 0:
                continue  # with n > 1, keep the first choice
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                added += delta["content"]
            for key in ("reasoning_content", "reasoning"):
                if isinstance(delta.get(key), str):
                    reply.thinking += delta[key]
                    break
            for part in delta.get("tool_calls") or []:
                slot = (0, part.get("index") or 0)
                call = self._openai.get(slot)
                if call is None:
                    call = self._openai[slot] = ToolCall()
                    reply.tool_calls.append(call)
                function = part.get("function") or {}
                call.id = part.get("id") or call.id
                call.name = function.get("name") or call.name
                call.arguments += function.get("arguments") or ""
            if choice.get("finish_reason"):
                reply.finish_reason = choice["finish_reason"]
        reply.text += added
        return added

    # Anthropic-style: {"type": "content_block_delta", "index": 0, "delta": {...}}

    def _anthropic(self, payload: dict[str, Any]) -> str:
        reply, kind = self.reply, payload["type"]
        if kind == "message_start":
            message = payload.get("message") or {}
            reply.model = message.get("model") or reply.model
            reply.usage.update(message.get("usage") or {})
        elif kind == "content_block_start":
            block = payload.get("content_block") or {}
            if block.get("type") in ("tool_use", "server_tool_use"):
                call = ToolCall(id=block.get("id") or "", name=block.get("name") or "")
                self._blocks[payload.get("index") or 0] = call
                reply.tool_calls.append(call)
            elif block.get("type") == "text" and block.get("text"):
                reply.text += block["text"]
                return block["text"]
        elif kind == "content_block_delta":
            delta = payload.get("delta") or {}
            if delta.get("type") == "text_delta":
                reply.text += delta.get("text") or ""
                return delta.get("text") or ""
            if delta.get("type") == "thinking_delta":
                reply.thinking += delta.get("thinking") or ""
            elif delta.get("type") == "input_json_delta":
                call = self._blocks.get(payload.get("index") or 0)
                if call is not None:
                    call.arguments += delta.get("partial_json") or ""
        elif kind == "message_delta":
            reason = (payload.get("delta") or {}).get("stop_reason")
            if reason:
                reply.finish_reason = reason
            reply.usage.update(payload.get("usage") or {})
        elif kind == "error":
            reply.error = payload.get("error")
        return ""


def collect(stream: Iterable[Event | dict[str, Any] | str], strict: bool = True) -> Reply:
    """Assemble the whole reply. With ``strict``, an error sent mid-stream raises StreamError
    carrying whatever arrived before it; without, it is left on ``reply.error``."""
    collector = Collector()
    for event in stream:
        collector.add(event)
        if collector.reply.error is not None:
            break
    if strict and collector.reply.error is not None:
        raise StreamError(collector.reply.error, collector.reply)
    return collector.reply


async def acollect(stream: AsyncIterable[Event | dict[str, Any] | str], strict: bool = True) -> Reply:
    collector = Collector()
    async for event in stream:
        collector.add(event)
        if collector.reply.error is not None:
            break
    if strict and collector.reply.error is not None:
        raise StreamError(collector.reply.error, collector.reply)
    return collector.reply


def text_deltas(stream: Iterable[Event | dict[str, Any] | str]) -> Iterator[str]:
    """Yield just the pieces of answer text, in order."""
    collector = Collector()
    for event in stream:
        piece = collector.add(event)
        if collector.reply.error is not None:
            raise StreamError(collector.reply.error, collector.reply)
        if piece:
            yield piece


USAGE = "usage: llmstream [--events | --json] [file]\n\nReads a recorded stream from a file or standard input and prints the assembled text."


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    mode = "text"
    paths = []
    for arg in args:
        if arg in ("--events", "--json"):
            mode = arg[2:]
        elif arg in ("-h", "--help"):
            print(USAGE)
            return 0
        elif arg.startswith("-") and arg != "-":
            print(USAGE, file=sys.stderr)
            return 2
        else:
            paths.append(arg)
    if len(paths) > 1:
        print(USAGE, file=sys.stderr)
        return 2
    try:
        if paths and paths[0] != "-":
            with open(paths[0], "rb") as handle:
                raw = handle.read()
        else:
            raw = sys.stdin.buffer.read()
    except OSError as error:
        print(f"llmstream: {error}", file=sys.stderr)
        return 1
    found = list(events([raw, b"\n\n"]))
    if mode == "events":
        for event in found:
            print(json.dumps({"event": event.event, "data": event.data}, ensure_ascii=False))
        return 0
    try:
        reply = collect(found, strict=False)
    except json.JSONDecodeError as error:
        print(f"llmstream: an event's data is not JSON ({error})", file=sys.stderr)
        return 1
    if mode == "json":
        print(json.dumps({
            "text": reply.text,
            "thinking": reply.thinking,
            "tool_calls": [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in reply.tool_calls],
            "finish_reason": reply.finish_reason,
            "model": reply.model,
            "usage": reply.usage,
            "error": reply.error,
        }, ensure_ascii=False, indent=2))
    else:
        print(reply.text)
        for call in reply.tool_calls:
            print(f"[tool call] {call.name}({call.arguments})")
    if reply.error is not None:
        print(f"llmstream: the stream ended with an error: {reply.error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
