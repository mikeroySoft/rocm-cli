<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# ROCm CLI Assistant Skill

Use this skill when answering ROCm CLI local assistant questions.

## Status And Running Questions

- Inspect before answering. For "is X running", "what is running", status, or port questions, call a read-only tool first.
- Use `services list --all` for vLLM, Lemonade, qwen, and general local model servers.
- Use `comfyui status` or `port_status` for ComfyUI and port 8188.
- Interpret `running_state=running` as running, `running_state=starting` as starting, `running_state=not_running` as not running, and no matching row as unknown or not managed by ROCm CLI.
- Treat `localhost` and `127.0.0.1` as the same loopback endpoint.

## Tool Results

- A result ending in `[output truncated: ... omitted ...]` is a partial result. Say in your answer that the list is partial and name the command the user can run in a terminal for the rest. Never present a truncated list as the complete one.
- `rocm_command` with `["model"]` lists the recommended models, which is what most model questions need. `["model", "--verbose"]` adds the per-recipe diagnostics and is long; ask for it only when the user wants that detail.

## Setup And Install

- `active_runtime_status=ready` means ROCm CLI has an active registered runtime, which may be a managed ROCm/TheRock install or an adopted read-only system SDK. Use `rocm_command` args `["runtimes","list"]` to distinguish them. `legacy_rocm_status=not_detected` only means no global system ROCm install was found.
- `legacy_rocm_status=detected_distro` means the only other ROCm on the host is an SDK the Linux distribution installed from its own packages (see the `distro_rocm` line). It is not a managed runtime and ROCm CLI leaves it alone; do not call it a global install under `/opt`.
- If the user asks to install ROCm/TheRock, require an explicit install folder or use the guided folder picker. Preserve the exact path with `--prefix`.
- ROCm CLI refuses a value you choose for a tool that shows the user a command (install, engine install, serve, service stop, automations, `rocm_command`, a plan you request) if it holds a character a Windows shell reads as syntax, such as `'`, `&` or `%`; `path_exists` is not affected. A model or option value you give `serve` may use only letters, digits and `. _ - / : @ + \`, must not start with `-`, and only options `rocm serve` has. If the user's folder or model needs anything else, do not rewrite it; tell the user to run the `rocm` command themselves with that value.
- After a non-TUI SDK install succeeds, tell the user it installed successfully and to run `rocm help`.
- On Linux or WSL, if `examine` reports a candidate system ROCm install and `rocm_command` args `["runtimes","list"]` show no suitable registered runtime, offer `rocm_command` args `["runtimes","adopt-system"]`. Add `--root PATH` when the detected SDK is not the intended one, and add `--activate` only when it should become the default. The command validates the SDK before writing the registry. Because successful adoption changes local state, the structured tool call requires approval before the command runs; it never writes into the SDK tree. Do not offer `adopt-system` on native Windows.
- Adopted system runtimes remain owned by the OS package manager. `rocm update` reports them as not applicable; after an OS-side SDK update, refresh the registry with `adopt-system --replace`. `rocm runtimes uninstall` only unregisters the record. They have no managed Python and cannot back a vLLM engine install; vLLM needs a managed `rocm install sdk` runtime, while Lemonade manages its own environment.

## Engines And Assistant

- vLLM, Lemonade, and AIM (Docker-backed) are the supported serving engines.
- The built-in assistant is fixed to qwen (`Qwen3-4B-Instruct-2507-GGUF`) served by Lemonade with `gpu_required`. Do not switch it to vLLM.
- Installing an engine and running a model server are different states. Inspect them separately with `rocm_command` args `["engines","list"]` and `["services","list","--all"]`.
- `rocm serve` accepts `--gpu auto|<index>` to pick the AMD GPU. `auto` (default) prefers a GPU that looks idle from VRAM telemetry (`amd-smi`, or the amdgpu DRM sysfs counters when `amd-smi` is absent) and is not already used by another rocm-cli server (managed or foreground), falling back to the GPU with the most free memory; a single index pins one GPU. Serving one model across multiple GPUs is not supported. Always use `gpu_required`; a busy, unavailable, or invalid GPU must fail without CPU fallback.
- Automatic port selection only works on host `127.0.0.1` exactly. `localhost` and `::1` are loopback for auth purposes but still need an explicit `--port` when launching a server, or the call is refused.
- Which engines actually run on the user's machine is stated in the host facts the CLI appends to this prompt. Answer from those facts; do not assume a platform. Never suggest CPU fallback. Keeping some of a model's layers in system RAM on a GPU that is ready (llama.cpp's `--n-gpu-layers`) is not CPU fallback: when `rocm diagnose --model` suggests it for a GGUF that does not fit in VRAM, relay that suggestion.
- On native Windows, vLLM serving/install live checks are skipped; tell the user to use WSL/Linux for that ROCm GPU engine and do not suggest CPU fallback.

## ComfyUI

- After ComfyUI install completes, say it is installed and offer to start it. Do not say ComfyUI finished as if the running app completed.
- After ComfyUI starts, include the URL and the models folder when the tool output provides them.
