# 54. Skills for agents, read once

Date: 2027-01-02

## Status

Accepted

## Context

An agent reads a skill when it needs it, which takes up to a few minutes on a
laptop CPU, in every session. `serve` saves the state after an agent's
instructions (ADR 52), but skills are not in them.

## Decision

- `skills` in `~/.thetaspool/config.yaml` lists skills from `~/.agents/skills`.
  `serve` puts their full text before the instructions of each request that has
  tools. A request without tools, a plain chat, does not change.
- `thetaspool prime <model>` is run once after the list changes. It reads the
  skills and saves the state after them in `~/.thetaspool/primed/<model>/`. A
  new state takes the place of the model's last one.
- `serve` loads that state. It never makes, changes or deletes one.
- To make the state, `prime` serves one request of the agent. Most templates put
  the tools before the instructions, so only the agent can make the same tokens.
- `prime` gives Pi the name of the local provider, so the request cannot go to a
  cloud model.

## Alternatives considered

- One state for each skill, joined as needed. A state depends on all the text
  before it. Three of four Qwen4 layers keep a running summary, which cannot be
  joined; attention keys and values could be, but only approximately.
- A state for each set of skills. Sets overlap, and each takes 150 MB or more.
- Put the skills in the agent's own settings. Then they come after text that
  changes with the agent and project.
- Prime inside `serve`. Each start with a new list would block the first user.

## Consequences

- One state serves all project folders. It fits one agent's tools, thinking level,
  skills, model file, backend and ThetaSpool version; after a change of these,
  prime again. Without a fitting state `serve` still works, and says so.
- The agent's own text after the skills is read once for each project, and then
  kept by ADR 52. Pi lists every installed skill there: about 4,800 tokens with
  54 skills.
- The list is for the whole server, and a change needs a restart. The skills take
  up context in every agent session.
- gpt-oss's template puts the date first, so its state is of use for one day.
  `prime` warns about it.
- Only Pi is supported. The port must be free while `prime` runs.
- An older ThetaSpool does not read a config file with `skills`.
