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
- `thetaspool prime <model>` is run once after the list changes. It saves the state
  after all the skills of the list in `~/.thetaspool/primed/<model>/`, in place of
  the model's last one. If the new list only adds to the end, it reads only that.
- `serve` puts the full text of the skills before the instructions of each request
  that has tools, and loads the state. A plain chat does not change. The list is
  the only choice: `serve` has no option for it.
- `serve` never makes, changes or deletes a primed state.
- `prime` first runs the agent once and takes the tools from its request, as most
  templates put them before the instructions. It answers that request itself, so
  the agent does not wait for the model. Pi gets the name of the local provider,
  so the request cannot go to a cloud model.

## Alternatives considered

- A state for each skill, joined as needed. A state depends on all the text before
  it. Three of four Qwen4 layers keep a running summary, which cannot be joined;
  attention keys and values could be, but only approximately.
- An option of `serve` that picks some of the list. Without joining, it is quick
  only for combinations with their own state, and eight skills have 255, of 90 MB
  or more each.
- Put the skills in the agent's own settings. Then they come after text that
  changes with the agent and project.
- Prime inside `serve`. Each start with a new list would block the first user.

## Consequences

- The state serves all project folders. It fits one agent's tools, thinking level,
  skill texts, model file, backend and ThetaSpool version; after a change of these,
  prime again. Until then `serve` still works, but reads what is not primed.
- Three skills with Qwen4 take about 150 MB.
- The agent's own text after the skills is read once for each project, and then
  kept by ADR 52. Pi lists every installed skill there: about 4,800 tokens with
  54 skills.
- The list is for the whole server, and a change needs a restart. The skills take
  up context in every agent session.
- gpt-oss's template puts the date first, so its state is of use for one day.
  `prime` warns about it.
- Only Pi is supported. The port must be free while `prime` runs.
- An older ThetaSpool does not read a config file with `skills`.
