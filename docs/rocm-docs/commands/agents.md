<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Agent harnesses

`rocm agents` configures a coding agent (an agent harness) that is installed on
this computer to use a local ROCm model server, and tests that the agent works
with it.

<!-- The synopsis block below is a deliberate copy of the README "Agent
     harnesses" section; edit it and the README together. -->
```
rocm agents
rocm agents <agent>
rocm agents <agent> --setup [--model MODEL] [--base-url URL]
                    [--agent-version VERSION] [--dry-run | [--yes] [--no-check]]
rocm agents <agent> --test  [--agent-version VERSION]
```

- `rocm agents` lists every supported agent and whether it is installed and
  configured.
- `rocm agents <agent>` inspects one agent and changes nothing. It shows the
  executable, version, configuration files, endpoint and model.
- `--setup` writes the configuration. `--test` runs the agent.

## Supported agents

| Name | Executable | Supported versions |
|---|---|---|
| `claude` | `claude` | 1.x and 2.x |
| `hermes` | `hermes` | 0.x |
| `openclaw` | `openclaw` | 2026.x |
| `codex` | `codex` | 0.x |
| `opencode` | `opencode` | 1.x |
| `qwen-code` | `qwen` | 0.x |
| `aider` | `aider` | 0.x |
| `continue` | `cn` | 1.x |
| `pi` | `pi` | 0.84.4 only |
| `omp` | `omp` | 18.x |

`pi` is the Earendil Works Pi coding agent and `omp` is Oh My Pi. They are
separate agents, and neither name is an alias for the other.

Setup and the test refuse a version that is not listed. `--agent-version` names
the version yourself, for example to prepare the configuration before the agent
is installed. `--test` needs the agent installed.

## Set up an agent

Preview the change, then apply it:

```
rocm agents claude --setup --dry-run
rocm agents claude --setup
```

`--dry-run` prints the server, the model and the settings that would change, and
writes nothing. Without it, setup shows the same plan and asks before it writes.
`--yes` approves the plan in advance, and is required when the input is not
interactive.

### Which server and model are used

Setup looks for a model server that `rocm serve` runs on this computer and that
is ready:

- With one ready server, setup uses it and its model.
- With several, `--model` selects the one that serves exactly that model.
- With no match, setup uses `http://127.0.0.1:11435/v1`. Start a server first
  with `rocm serve <model>`, or pass `--model` to plan without one.
- `--base-url` names the server yourself. It must be an HTTP address on this
  computer. Without `--model`, the server must offer exactly one model.

### The check after setup

After writing, setup sends the server a request in the form the agent uses, with
the configured model. If that fails, setup restores the previous configuration
and exits with an error. `--no-check` keeps the configuration without sending
the request.

### Pi

Setup changes two files in `~/.pi/agent`, or in the folder that
`PI_CODING_AGENT_DIR` names:

- `models.json` gets a `rocm-local` provider with the server's address, a
  placeholder API key and the model.
- `settings.json` gets that provider and model as the default.

Both change together: if one cannot be written, the other is restored. A
project's `.pi/settings.json`, or a model you choose on Pi's command line or in
a session, takes precedence over these files. Setup warns about project settings
and does not change them.

### Oh My Pi

Setup adds a `rocm-local` provider and the model to `models.yml` in the active
profile's folder. After the check passes, it asks whether to make
that model the default for new sessions, which it stores as
`modelRoles.default` in `config.yml`. The default stays as it was if you answer
no or the input is not interactive. `--yes` does not answer this question; run
setup again at a terminal to choose the default later.

The profile's folder is `~/.omp/agent`, with these exceptions:

- `PI_CONFIG_DIR` replaces `.omp`.
- `PI_CODING_AGENT_DIR` replaces the whole folder of the default profile.
- A profile named by `OMP_PROFILE`, or by the older `PI_PROFILE`, uses
  `profiles/<name>/agent` under the `.omp` folder.

A project's `.omp/config.yml`, files named by `PI_CONFIG_FILES`, and Oh My Pi's
own `--config` and `--model` options take precedence over these files. Setup
warns when project settings or `PI_CONFIG_FILES` may do so.

## Test an agent

```
rocm agents claude --test
```

The test runs the installed agent in a temporary folder, not in your project. It
asks the agent to read back a random value from a file, and passes when the
value appears in the agent's answer and the file is unchanged. The agent runs
with restricted options where it has them, and might leave its own cache or
session files in the temporary folder.
