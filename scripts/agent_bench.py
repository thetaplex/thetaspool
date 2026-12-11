"""Agent-turn benchmark: replay a fixed tool-using task against an
OpenAI-compatible server and report the time per turn.

    uv run scripts/agent_bench.py --url http://127.0.0.1:8080/v1 [--task docs|code]

`docs`: a short task over docs/ (list, read, answer). `code`: a longer task over
the Rust sources, whose context grows past 10k tokens. Greedy decoding
(temperature 0) keeps runs comparable. Standard library only.
"""

import argparse
import json
import pathlib
import time
import urllib.request

REPO = pathlib.Path(__file__).resolve().parent.parent
TASKS = {
    "docs": (
        REPO / "docs",
        "Which architecture decision record chose the weight file format, "
        "and what are the two main reasons it gives? Quote the file name.",
    ),
    "code": (
        REPO / "src",
        "Two questions about this Rust inference engine. (1) When the expert cache "
        "evicts an expert, how does its memory get back to the operating system? "
        "Name the type and functions involved. (2) How does the MoE layer choose and "
        "weight its experts for each token? Read the relevant code before answering, "
        "and cite file names and function names.",
    ),
}
ROOT = REPO / "docs"
SYSTEM = (
    "You are a coding agent working in a repository folder. "
    "Use the tools to look at files before you answer. Be brief."
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and folders in a directory, relative to docs/.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Directory, e.g. '.' or 'adr'"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search files for a regular expression. Returns matching lines as path:line: text.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}, "path": {"type": "string", "description": "Directory or file, default '.'"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file, relative to docs/.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]


def run_tool(name: str, args: dict) -> str:
    p = (ROOT / args.get("path", ".")).resolve()
    if ROOT not in (p, *p.parents):
        return "error: path outside docs/"
    if name == "list_dir":
        if not p.is_dir():
            return f"error: {args.get('path')} is not a directory"
        return "\n".join(sorted(x.name + ("/" if x.is_dir() else "") for x in p.iterdir()))
    if name == "grep":
        import re

        try:
            rx = re.compile(args.get("pattern", ""))
        except re.error as e:
            return f"error: {e}"
        files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())
        hits = [
            f"{f.relative_to(ROOT)}:{i}: {line.strip()}"
            for f in files
            for i, line in enumerate(f.read_text(errors="replace").splitlines(), 1)
            if rx.search(line)
        ]
        return "\n".join(hits[:50]) or "no matches"
    if name == "read_file":
        return p.read_text() if p.is_file() else f"error: no file {args.get('path')}"
    return f"error: unknown tool {name}"


def chat(url: str, model: str, messages: list, effort: str) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "tools": TOOLS,
        "temperature": 0,
        "max_tokens": 1024,
        "reasoning_effort": effort,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--effort", default="off", help="reasoning_effort: off, low, high, xhigh")
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--task", choices=TASKS, default="docs")
    a = ap.parse_args()
    global ROOT
    ROOT, task = TASKS[a.task]

    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    total = 0.0
    print("turn  seconds  prompt  cached  generated  action")
    for turn in range(1, a.max_turns + 1):
        t = time.time()
        r = chat(a.url, a.model, messages, a.effort)
        dt = time.time() - t
        total += dt
        msg = r["choices"][0]["message"]
        u = r.get("usage", {})
        cached = u.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        calls = msg.get("tool_calls") or []
        action = ", ".join(f"{c['function']['name']}({c['function']['arguments']})" for c in calls) or "answer"
        print(f"{turn:4}  {dt:7.1f}  {u.get('prompt_tokens', 0):6}  {cached:6}  {u.get('completion_tokens', 0):9}  {action}")
        messages.append({k: v for k, v in msg.items() if k in ("role", "content", "reasoning_content", "tool_calls")})
        if not calls:
            print(f"\nanswer: {msg.get('content', '').strip()}")
            break
        for c in calls:
            args = json.loads(c["function"]["arguments"] or "{}")
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": run_tool(c["function"]["name"], args)})
    print(f"\n{turn} turns in {total:.1f} s ({total / turn:.1f} s per turn)")


if __name__ == "__main__":
    main()
