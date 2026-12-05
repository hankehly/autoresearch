---
status: accepted
---

# A task is a folder in one repo

The project is being made to run on more than one task: the made-up town, the Tokyo area's
daily peak demand, and others later. We decided that a task is a folder in this repo,
`tasks/<name>/`, and that every command is given that folder's path. The framework (the
loop, the judge, the ledger code, the sandboxes and the tests) is never copied.

Example: `uv run loop.py run 5 --task tasks/town` runs five turns on the town, and the same
command with `--task tasks/tepco` runs them on Tokyo's peak demand. A task whose results
must stay private keeps its folder outside this repo, in a private repo that holds only
that folder, and is run the same way with that path.

## Considered options

- **One repo per task, each made from a template repo.** No file would have to move: the
  ledger, the history and the as-of date already sat together. But a fix to the loop would
  have to be copied into every task's repo by hand. Changing the framework also means
  testing the change on the town and on a real task at once, and across repos that means
  keeping copies in step, which is slow and easy to get wrong.
- **One branch per task.** The same copying, and a branch that is never merged is a second
  repo in everything but name.
- **A task is a folder.** Chosen. One checkout, one commit and one test run cover the
  framework and every task in the repo. The cost is that `main` holds the framework and the
  example tasks together, split by folder and not by repo.

## Consequences

- Everything that belongs to one task is in its folder: its settings (`task.toml`), what its
  agent is shown (`agent/`: the brief, the champion and the agent's ledger), the loop's
  record (`state/`), its data (`data/`, not in git) and its scripts.
- The top-level `agent/` folder holds only what is the same for every task: `practice.py`
  and the brief's loop rules. An agent is shown those, its task's own `agent/` folder and
  the three settings `practice.py` needs (as values, in `settings.json`), and nothing else.
- No command has a default task. The task's path replaces the two environment variables
  that pointed the loop at another data folder and another as-of file.
- The framework imports nothing from `tasks/`.
- The automatic tests run on the town only, because its data is made in seconds and needs
  no network. A task whose data comes from outside is checked by a command run by hand.
  The code that reads its files may still be tested, on made-up files with no network.
- This repo is public, so everything committed under `tasks/` is public. A private task
  lives outside it, as in the example above.
- A private task's ledger does not record which version of the framework produced it. Add
  that only if it causes a problem.
