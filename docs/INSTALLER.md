# Guided native installation

Run the installer from a checkout of Tintero. It uses Python 3.10+ with venv and pip. On Debian or Ubuntu, install the matching `python3-venv` package if prompted. The check runs with the Python standard library. Run as your normal user.

| Task | Linux | Windows PowerShell |
| --- | --- | --- |
| Open the graphical installer | `./install-web.sh` | `.\INSTALL-TINTERO-WEB.bat` |
| Inspect hardware | `./install.sh --check` | `.\INSTALL-TINTERO.bat --check` |
| Review and install | `./install.sh` | `.\INSTALL-TINTERO.bat` |
| Start the saved configuration | `./install.sh --start` | `.\INSTALL-TINTERO.bat --start` |

## Graphical installer

The wizard uses the first Spanish or English entry in your browser’s language preferences, including regional variants. It defaults to English if neither language is listed. External tool errors and terminal output keep their original wording.

[Preview the configuration screen in Spanish](assets/web-installer-es.png)

Double-click `INSTALL-TINTERO-WEB.bat` on Windows. On Linux, open `INSTALL-TINTERO.desktop` from the checkout if your desktop supports local launchers. You may need to enable **Allow Launching** first. Keep the launcher in the checkout. Alternatively, run `./install-web.sh`. Both launchers use the same `--web` mode as `./install.sh --web` and `.\INSTALL-TINTERO.bat --web`. Options such as `--model qwen4`, `--models-dir` and `--no-start` prefill the form.

Keep the terminal open. If the browser does not open, copy the private link printed in the terminal into a browser on the same machine. The wizard uses the Python standard library and local assets. It listens on a random port on `127.0.0.1` and requires the session token in that link. Review your hardware, model, disk space and download size before confirming. The wizard uses the same installation, checksum and inference checks as the terminal installer. Only one installation can write to a checkout at a time.

The wizard closes its port when the browser acknowledges the result, or after one minute if the browser has gone away. The result remains visible until you leave or refresh the page. Before installation, the wizard expires after 15 minutes without a plan request. Closing the tab during installation does not interrupt the work. The original link reconnects while the wizard is running. Installation stages and errors are recorded in `.tintero/install.log`. Run the launcher again to retry.

By default, **Open Tintero** takes you to the separate local server once it is ready. Keep its terminal open until you want to stop Tintero with Ctrl+C. To finish without a running server, select **Don't start Tintero afterwards**.

## Terminal installer

On Windows you can also double-click `INSTALL-TINTERO.bat`. Choose **p** to select a profile, **b** to force compilation, **y** to accept the displayed plan or Enter to exit. The server listens on `127.0.0.1:8085` until Ctrl+C. Use `--port 8086` to change the port for that run.

## Hardware and prerequisites

The installer uses the same probes as [Tintero doctor](../serve/doctor.py). It chooses the GPU with the most free VRAM from the detected devices. Use `--gpu 1` to override the index. On mixed-vendor machines the probe prefers NVIDIA. GPU memory is evaluated per device. The estimates use the memory budgets in [planner.py](../installer/planner.py). A successful check is provisional until the engine generates tokens.

- **Windows x64 CUDA** requires NVIDIA drivers and `nvidia-smi`. The pinned v0.4.0 archive includes CUDA libraries for SM 80, 86, 89 and 120 with driver 570+.
- **Linux x86_64 or aarch64 CUDA** uses the Ubuntu 24.04 release with driver 580+ and loadable CUDA 13 runtime, cuBLAS and OpenMP libraries for supported architectures.
- **Linux x86_64 HIP** uses AMD KFD device access. The gfx1100 binary requires ROCm 7 with hipBLAS and OpenMP. The gfx1201 profile builds from source and is experimental.
- **Source builds** require a C++20 compiler and either CUDA Toolkit with `nvcc` on PATH or ROCm with clang++ and hipBLAS under `ROCM_PATH` (default `/opt/rocm`). On Windows install Visual Studio C++ Build Tools. The launcher tries to load the x64 environment via vswhere. Windows HIP is experimental and also needs `hipInfo.exe` on PATH and `HIP_PATH`.
- Drivers, system libraries and GPU SDKs are managed by the host. The installer installs Python dependencies and, for builds, CMake and Ninja into `.tintero/venv`. It selects the source build if there is no suitable pinned binary. Use `--build` for local engine changes.

## Models and storage

Inkling is the default. The [Inkling presets](PRESETS.md) cover CUDA 12 GB with 32 GB host RAM, CUDA 24 GB and 80 GB, DGX Spark, gfx1100 and gfx1201. The installer downloads IQ4_NL (17.6 GB) and exports its tokenizer. DGX Spark also downloads the 636 MB MTP file. [Qwen4](qwen4/README.md) uses CUDA and reads its tokenizer from the model. The IQ3_XXS download includes the n-gram shard (37.3 GB total). Q4_K_M uses three shards (32.9 GB total). Allow an additional 3 GiB for binary installs or 6 GiB for source builds. Use `--models-dir /mnt/data/models` to reuse or store models on another disk. The installer checks available space separately when that directory is on another filesystem. The gfx1201 profile uses [staged loading](HIP-PORT.md#radeon-ai-pro-r9700) for low-RAM hosts.

The installer verifies SHA-256 against [pinned releases and Hugging Face revisions](../installer/artifacts.py). It reuses matching files in `models/`, resumes partial model downloads when the server supports ranges, and stops on a conflicting file. Re-run the same command after an interruption. If an existing model has a different hash, move it aside before retrying.

The installer validates the model on a temporary loopback port. After a health check and a short generation, it stops that server and saves `.tintero/config.json`. By default it then loads the model a second time on the requested port using the saved profile, so changes to the thinking budget and context size persist across restarts. Use `--no-start` to skip this second load. Failed validation leaves the previous configuration file in place. The engine, tokenizer, environment and cached archive are shared between runs. Keep the checkout when using `--start`.

## Automation

```sh
./install.sh --check --json
./install.sh --list-profiles
./install.sh --dry-run --model qwen4 --build
./install.sh --auto --model qwen4 --no-start
./install.sh --auto --profile cuda-12gb-tiered --gpu 0
./install.sh --auto --build --no-model
```

Checks, profile listing and dry runs do not download or install anything. Exit code 2 indicates a blocked plan or invalid arguments. Installation errors return 1. Use `--auto` to accept downloads without prompting. With `--no-start` the validation server stops after the inference check. With `--no-model` the installer only prepares dependencies and verifies the engine executable. Run again without that flag to create a launchable profile.
