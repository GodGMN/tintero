"""Start the upstream llama.cpp HTTP server for an experimental text preset."""
import os
from pathlib import Path


def launch(args, cfg, api_keys, child_env):
    supported = {"backend", "model", "model_name", "exe", "context", "host", "port", "gpu", "api_key"}
    unknown = cfg.keys() - supported
    if unknown:
        raise ValueError(f"unsupported llama.cpp preset settings: {', '.join(sorted(unknown))}")
    for option in ("tokenizer", "script", "idle_unload", "fit_max_tokens", "mcp_config", "parent_pipe"):
        if getattr(args, option) is not None and getattr(args, option) is not False:
            raise ValueError(f"--{option.replace('_', '-')} is unsupported for llama.cpp presets")

    exe = args.llama_bin or cfg.get("exe", "llama-server")
    if not isinstance(exe, str) or Path(exe).stem not in ("llama", "llama-server"):
        raise ValueError("--llama-bin or exe must name llama or llama-server")
    model = args.model or cfg.get("model")
    if not isinstance(model, str) or not Path(model).is_file():
        raise ValueError("GGUF file missing: set --model to its path")
    context = cfg.get("context", 2048)
    if type(context) is not int or context < 1:
        raise ValueError("context must be a positive integer")
    alias = cfg.get("model_name")
    if not isinstance(alias, str) or not alias.strip():
        raise ValueError("model_name must contain the served model alias")
    host = args.host or cfg.get("host") or "127.0.0.1"
    port = args.port if args.port is not None else cfg.get("port", 8095)
    if not isinstance(host, str) or type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("set a host and a port between 1 and 65535")

    if args.gpu is not None:
        cfg["gpu"] = args.gpu
    env = child_env(cfg)
    if api_keys:
        if any(any(c in key for c in ',"\r\n\0') for key in api_keys):
            raise ValueError("llama.cpp preset API keys cannot contain commas, quotes or control characters")
        env["LLAMA_API_KEY"] = ",".join(api_keys)
    elif args.api_key or cfg.get("api_key"):
        raise ValueError("api_key contains no usable keys")
    command = [exe]
    if Path(exe).stem == "llama":
        command.append("serve")
    command += ["-m", model, "-c", str(context), "-np", "1", "--alias", alias, "--jinja",
                "--reasoning", "off", "--host", host, "--port", str(port)]
    print(f"[tintero] starting experimental llama.cpp text server on {host}:{port}", flush=True)
    os.execvpe(exe, command, env)
