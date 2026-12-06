# Autonomy at Scale

Development environment for **Autonomy at Scale: Online Optimization for Industrial Robot Fleet
Motion Planning**. The Python 3.12 package is `autonomy_at_scale`.

## Setup and verification

From the repository root, with Docker running and Docker Compose v2 or newer and GNU Make installed:

```sh
make build
make verify
```

Docker selects the native Linux image for the host architecture. The build installs the package and
its research and development dependencies using `uv sync --locked`.

| Target | Function |
| --- | --- |
| `make help` | List the targets. |
| `make build` | Build the development image from the lockfile. |
| `make shell` | Open Bash in the development container. |
| `make format` | Apply Ruff formatting to source and tests. |
| `make lint` | Run Ruff lint checks. |
| `make typecheck` | Run Pyright. |
| `make test` | Run pytest. |
| `make verify` | Check formatting, lint, types, and tests. |

The container sees edits under `src/autonomy_at_scale/` and `tests/` immediately. Files written to
`/workspace/outputs/` persist in the repository's `outputs/` directory. Inside `make shell`, run
`make verify` directly. Run `make build` again after changes to the lockfile, project configuration,
Dockerfile, or Makefile. To regenerate the lockfile after editing dependencies, run `uv lock --python
3.12` on the host with uv 0.12.10 and Python 3.12, then rebuild.

GitHub Actions is configured to run the same `make build` and `make verify` commands. See the
[verification record](docs/p0.1.md) for results and platform coverage.
