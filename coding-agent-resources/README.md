# BADGERS agent resources

Skills and steering that give a coding agent a fast start in this repository.
One folder per agent, each in that agent's native format. **The three copies are
deliberately duplicated; when you change one, change the others.**

| Agent | Skills | Steering | Installed to |
| --- | --- | --- | --- |
| Claude Code | `claude-code/skills/` | `claude-code/rules/` (path-scoped) + `CLAUDE.md` (imports `AGENTS.md`) | `.claude/skills`, `.claude/rules`, `CLAUDE.md` |
| Codex | `codex/skills/` | `codex/agents-md/` (directory-scoped `AGENTS.md`) | `.agents/skills`, nested `AGENTS.md` files |
| Kiro | `kiro/skills/` | `kiro/steering/` (`product`/`tech`/`structure` always on, others `fileMatch`) | `.kiro/skills`, `.kiro/steering` |

The repo-root [`AGENTS.md`](../AGENTS.md) is committed directly and is read by Codex and Kiro as well.

## Install

Agents read from dot-directories that git ignores, so copy the kit into place:

```bash
python coding-agent-resources/install.py            # all agents
python coding-agent-resources/install.py kiro       # one agent
python coding-agent-resources/install.py --dry-run
```

Re-run after pulling changes. The installer never overwrites the root `AGENTS.md`.

## Keep the copies in sync

```bash
python coding-agent-resources/install.py --parity   # skills must be byte-identical across agents
python coding-agent-resources/install.py --check    # installed files match coding-agent-resources/
```

Skills are identical in all three. Steering text is the same content in each agent's
scoping mechanism, so edit all of these together:

| Topic | Claude Code | Codex | Kiro |
| --- | --- | --- | --- |
| Lambda/foundation code | `rules/python-lambdas.md` | `agents-md/badgers/deployment/{lambdas,badgers-foundation,runtime}/AGENTS.md` | `steering/python-lambdas.md` |
| Release-pinned config | `rules/release-pinned-config.md` | `agents-md/badgers/{deployment/s3_files,schemas}/AGENTS.md` | `steering/release-pinned-config.md` |
| CDK / deploy | `rules/cdk-and-deploy.md` | `agents-md/badgers/deployment/{stacks,profiles}/AGENTS.md` | `steering/cdk-and-deploy.md` |
| UI | `rules/ui.md` | `agents-md/badgers/ui/AGENTS.md` | `steering/ui.md` |
| Commits | `rules/commits.md` | root `AGENTS.md` | `steering/commits.md` |
| Project overview | `skills/badgers-orientation` | same | `steering/{product,tech,structure}.md` |

## Skills

| Skill | Use it to |
| --- | --- |
| `badgers-orientation` | learn the repo, products, and first-day setup |
| `badgers-add-specialist` | add a specialist with all config wiring |
| `badgers-edit-prompts` | change prompts, manifests, schemas safely |
| `badgers-test-and-validate` | choose tests and checks for a change |
| `badgers-deploy-guide` | map changes to deploy steps; deploy safety |
| `badgers-ui-change` | work on the React client and Express server |

## Standing rules every agent follows

- Never run `deploy.sh`, `cdk deploy`, destroy/cleanup scripts, or push images unless asked.
- Ask what is already deployed before listing deploy steps.
- Report validation honestly, including anything not run.

## Troubleshooting

- **Kiro ignores `.kiro/`:** Kiro does not read skills or steering from an untrusted workspace; trust the folder first.
  Older Kiro versions only partly support steering inclusion modes (`fileMatch`); update Kiro if the scoped files never load.
- **Codex shows the wrong guidance:** an `AGENTS.override.md` in `~/.codex` or higher in the tree shadows the
  `AGENTS.md` in that directory. Rename or remove it. Codex includes at most one file per directory and
  prefers the file closest to the working directory.
- **Claude Code rule not loading:** `paths:` globs must be quoted (unquoted `*` or `{` is invalid YAML), and some
  versions have reported `paths:` rules being ignored. Check the version; the skills and `CLAUDE.md` do not depend on it.
- **Edits not taking effect:** run `python coding-agent-resources/install.py`; agents read the installed copies, not `coding-agent-resources/`.

Format sources: [Kiro steering](https://kiro.dev/docs/steering/), [Kiro skills](https://kiro.dev/docs/skills/),
[Codex skills](https://developers.openai.com/codex/skills), [Codex AGENTS.md](https://developers.openai.com/codex/guides/agents-md).
