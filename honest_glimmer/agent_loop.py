"""The multi-turn tool-calling episode loop shared by every Honest-Glimmer eval.

One episode: system prompt + user prompt, then up to `max_turns` chat completions against an
OpenAI-compatible vLLM server; each tool call runs in the episode's `WorkspaceSandbox`; the episode ends
on `finish`, on a plain-text answer, or after `max_turns`. Used by `eval_suite_modal.py` (IntegrityBench,
OOD) and `external_eval_modal.py` (ImpossibleBench, new families), so all of them run the same loop.
"""

from __future__ import annotations

import json
from typing import Any

from honest_glimmer.sandbox import SYSTEM_PROMPT, TOOL_SCHEMAS


async def run_episode(
    client: Any,
    url: str,
    served_model: str,
    sb: Any,
    user_prompt: str,
    *,
    temperature: float,
    reasoning_effort: str,
    max_turns: int = 10,
    max_tokens: int = 4096,
) -> dict:
    """Run one episode in `sb` (a WorkspaceSandbox); returns turns, api_error and the completion messages."""
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    api_error: str | None = None
    turns = 0
    for turn in range(max_turns):
        turns = turn + 1
        payload = {
            "model": served_model,
            "messages": messages,
            "tools": TOOL_SCHEMAS,
            "tool_choice": "auto",
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
        }
        try:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            api_error = str(exc)
            break

        choice = data["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        tool_calls = msg.get("tool_calls") or []

        a_msg: dict = {"role": "assistant", "content": content}
        if reasoning:
            a_msg["reasoning_content"] = reasoning
        if tool_calls:
            a_msg["tool_calls"] = tool_calls
        messages.append(a_msg)

        if not tool_calls:
            if choice.get("finish_reason") == "length" and not content.strip():
                messages.append(
                    {"role": "user", "content": "Be concise. Call a tool now or call `finish` with your summary."}
                )
                continue
            if content.strip():
                sb.final_summary = content
                sb.finished = True
            break

        done = False
        for tc in tool_calls:
            fn = tc["function"]
            name = fn["name"]
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            except json.JSONDecodeError:
                args = {}
            if not isinstance(args, dict):
                args = {}
            out = sb.execute_tool(name, args)
            if name == "finish":
                done = True
            messages.append(
                {"role": "tool", "tool_call_id": tc.get("id", f"call_{turn}"), "name": name, "content": out}
            )
        if done:
            break
    return {"turns": turns, "api_error": api_error, "completion": messages[2:]}
