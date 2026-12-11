"""Registry for the native engine's immutable LoRA generations."""
from __future__ import annotations

import itertools
import os
import queue
import re
import shutil
import stat
import tempfile
import threading
import weakref
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Adapter:
    name: str
    generation: int
    path: Path
    scale: float


class LiveLora:
    def __init__(self, service, directory: Path):
        self.service = service
        self.directory = directory
        self.aliases = {}
        self.lock = threading.Lock()
        self.ids = itertools.count(1)
        self.retired = queue.SimpleQueue()
        self.worker = threading.Thread(target=self._retire, daemon=True)
        self.worker.start()

    def names(self):
        with self.lock:
            return sorted(self.aliases)

    def resolve(self, name):
        if not isinstance(name, str) or not name:
            raise ValueError("model must be a nonempty string")
        if name == self.service.model:
            return None
        with self.lock:
            return self.aliases[name]

    def _copy(self, path, destination):
        if not isinstance(path, str) or not path or "\x00" in path:
            raise ValueError("lora_path must name a local GGUF file")
        try:
            source = (self.directory / path).resolve(strict=True)
            relative = source.relative_to(self.directory)
            if source.suffix.lower() != ".gguf":
                raise ValueError()
            with ExitStack() as stack:
                if os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW"):
                    flags = os.O_DIRECTORY | os.O_NOFOLLOW
                    parent = os.open(self.directory, flags)
                    stack.callback(os.close, parent)
                    for part in relative.parts[:-1]:
                        parent = os.open(part, flags, dir_fd=parent)
                        stack.callback(os.close, parent)
                    fd = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
                    stream = stack.enter_context(os.fdopen(fd, "rb"))
                else:
                    if not source.is_file():
                        raise ValueError()
                    stream = stack.enter_context(source.open("rb"))
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError()
                with destination.open("wb") as target:
                    shutil.copyfileobj(stream, target)
        except (OSError, RuntimeError, ValueError):
            raise ValueError("lora_path must name a readable GGUF file inside the adapter directory") from None

    def load(self, name, path, scale):
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._/-]{0,127}", name):
            raise ValueError("lora_name must start with a letter or digit and use at most 128 characters from A-Z, a-z, 0-9, . _ / -")
        if name == self.service.model:
            raise ValueError("lora_name is reserved for the base model")
        workdir = tempfile.TemporaryDirectory(prefix="tintero-lora-")
        adapter = Adapter(name, next(self.ids), Path(workdir.name) / "adapter.gguf", scale)
        try:
            self._copy(path, adapter.path)
            engine = self.service.engine
            if getattr(engine, "multi", 0) and engine.alive():
                if self.service.stopping:
                    raise ValueError("the server is stopping")
                engine.ensure_lora(adapter)
                weakref.finalize(adapter, self.retired.put, (adapter.generation, workdir))
                with self.lock:
                    self.aliases[name] = adapter
            else:
                with self.service.fifo:
                    if self.service.stopping:
                        raise ValueError("the server is stopping")
                    self.service.ensure_engine()
                    self.service.engine.ensure_lora(adapter)
                    weakref.finalize(adapter, self.retired.put, (adapter.generation, workdir))
                    with self.lock:
                        self.aliases[name] = adapter
        except BaseException:
            workdir.cleanup()
            raise

    def unload(self, name):
        if not isinstance(name, str) or not name:
            raise ValueError("lora_name must be a nonempty string")
        with self.lock:
            del self.aliases[name]

    def _retire(self):
        while (item := self.retired.get()) is not None:
            generation, workdir = item
            try:
                engine = self.service.engine
                if getattr(engine, "multi", 0):
                    engine.release_lora(generation)
                else:
                    with self.service.fifo:
                        engine.release_lora(generation)
                workdir.cleanup()
            except (OSError, RuntimeError, ValueError) as error:
                print(f"[tintero] could not retire LoRA generation {generation}: {error}", flush=True)

    def close(self):
        with self.lock:
            self.aliases.clear()
        self.retired.put(None)
        self.worker.join(timeout=1)
