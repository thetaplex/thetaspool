# 52. Prompt states on disk

Date: 2027-01-02

## Status

Accepted

## Context

An agent starts each conversation with the same instructions and tool
definitions, often 3,000 to 5,000 tokens. `serve` keeps the state after them in
memory, but a restart loses it, and `--states` can push it out. On a laptop CPU
it then takes one to two minutes to read them again.

## Decision

`serve` saves the state after the tokens before the first user message, and
loads it when a later prompt starts with the same tokens.

- Only that state goes to disk: no user message and no reply. The instructions
  can still hold private text, so on macOS and Linux only the user can read the
  files. On Windows they are in the user's profile folder.
- The files are in `~/.thetaspool/states`. It keeps the four most recently used.
- A prompt needs at least 256 tokens before the first user message.
- A file is used only for the same tokens, model files, ThetaSpool version,
  backend and draft setting. A hash finds a damaged file, which is not used.
- It is on by default. `--no-saved-states` turns it off.

## Alternatives considered

- Save the whole conversation. It would help a resumed session more, but it
  writes user messages to disk, and hundreds of megabytes each turn.
- Save on request, as llama.cpp's `--slot-save-path` does. Agents do not ask.

## Consequences

- The text does not change: the state is the one that the same prompt made.
- Each new set of instructions writes one file, about 49 KB per token for
  gpt-oss-20b: 190 MB for 3,863 tokens. Qwen4 takes 182 MB for 4,297 tokens, and
  Gemma 4 takes 941 MB for 4,176, and Inkling 2 Mini 898 MB for 4,548, so four
  files of those can take 4 GB.
- Any change in the instructions makes a new state. gpt-oss's template puts the
  date first, so its first turn of each day reads everything.
- gpt-oss-20b on the CPU (M3 Pro), a prompt of 3,882 tokens as the first
  request after a restart, with a short reply: 2.2 s with a saved state and
  36.9 s without (one run each).
