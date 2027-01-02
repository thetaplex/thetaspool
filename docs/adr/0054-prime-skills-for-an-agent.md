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
- `thetaspool prime <model>` saves states in `~/.thetaspool/primed/<model>/`: one
  for each skill, and one for the whole list. It keeps states that still fit, and
  deletes the model's others.
- `serve` puts the full text of the skills before the instructions of each request
  that has tools, and loads their state. `--skills A,B` picks some of the list, and
  `--skills none` none; the default is all. A plain chat does not change.
- `serve` never makes, changes or deletes a primed state.
- `prime` first runs the agent once and takes the tools from its request, as most
  templates put them before the instructions. It answers that request itself, so
  the agent does not wait for the model. Pi gets the name of the local provider,
  so the request cannot go to a cloud model.

## Alternatives considered

- Join the states of the picked skills. A state depends on all the text before it.
  Three of four Qwen4 layers keep a running summary, which cannot be joined;
  attention keys and values could be, but only approximately.
- A state for each set of skills. Eight skills have 255 sets, of 90 MB or more each.
- Put the skills in the agent's own settings. Then they come after text that
  changes with the agent and project.
- Prime inside `serve`. Each start with a new list would block the first user.

## Consequences

- A pick of several skills, but not all, loads the state of the first one in the
  config's order. `serve` reads the others once, and says so; ADR 52 then keeps
  the result.
- The states serve all project folders. They fit one agent's tools, thinking level,
  skill texts, model file, backend and ThetaSpool version; after a change of these,
  prime again.
- Three skills with Qwen4 take 490 MB in four files.
- The agent's own text after the skills is read once for each project, and then
  kept by ADR 52. Pi lists every installed skill there: about 4,800 tokens with
  54 skills.
- The pick is for the whole server, and a change needs a restart. The skills take
  up context in every agent session.
- gpt-oss's template puts the date first, so its state is of use for one day.
  `prime` warns about it.
- Only Pi is supported. The port must be free while `prime` runs.
- An older ThetaSpool does not read a config file with `skills`.
