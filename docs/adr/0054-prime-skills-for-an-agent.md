# 54. Prime skills for an agent

Date: 2027-01-02

## Status

Accepted

## Context

An agent reads a skill when it needs it, which takes one to four minutes each on
a laptop CPU. `serve` saves the state after an agent's instructions (ADR 52), but
skills are not in them, and it keeps only the four most recent states.

## Decision

`thetaspool prime <model> --skills A,B --agent pi` is run once for a project.

- It joins the full text of the skills, from the project's `.agents/skills` or
  `~/.agents/skills`, into one file in `~/.thetaspool/primers`.
- It starts a server, lets Pi send one request with that file in its system
  prompt, and stops the server. So the saved tokens are exactly those Pi sends.
- It moves the state to `~/.thetaspool/primed`. `serve` reads that folder, and
  never writes to it or deletes from it.
- It prints the command that starts Pi with the same file.
- It uses only the Pi provider whose `baseUrl` is the local server, and passes it
  by name, so the request cannot go to a cloud model.

## Alternatives considered

- Prime inside `serve`. Each start would pay for it, or block the first user.
- Build the prompt in ThetaSpool. Pi's prompt changes with its version, tools and
  settings, and one different token makes the state useless.
- Use a server that is already running. If it has read the skills, it does not
  write them again, so `prime` could not tell that it worked.
- Shorten the skills. That changes what they say, so it is the user's choice.

## Consequences

- A state fits one model, project folder, agent setup and ThetaSpool version: Pi
  puts the folder in its system prompt. After a change, prime again.
- The skills are in every conversation and take up context.
- Old states stay until the user deletes them: 285 MB for 8,107 tokens of Qwen4.
- gpt-oss's template puts the date first, so its state is of use for one day.
  `prime` warns about it.
- The port must be free while it runs.
