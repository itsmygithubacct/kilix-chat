"""Use the licensed Kilix GGUF through a local llama.cpp server for one reply."""
from __future__ import annotations

from contextlib import contextmanager
import http.client
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import time

from kilix_chat.diffusion import Cancelled, Reply
from kilix_chat.prompt import text_of

ID = "qwen3.5-4b-q4km"
LABEL = "Qwen3.5-4B Q4_K_M  [llama.cpp]"
CONTEXT = 32768
FILE = "Qwen3.5-4B-Q4_K_M.gguf"
MANIFEST = "555b4751e90246426c9b1d98fc5a86966c29cd566da1d770f72d003203366587"
HOST = "127.0.0.1"


def verified_model():
    """Verify the licence receipt and both files before starting any runtime."""
    try:
        proc = subprocess.run(["kilix", "models", "verify", ID], stdin=subprocess.DEVNULL,
                              capture_output=True, check=True, timeout=300)
        record = json.loads(proc.stdout)
        path = Path(record["root"]) / "assets" / ID / FILE
        if (record["verified"] == ID and record["manifest_digest"] == MANIFEST
                and record["declared_files_verified"] == 2 and path.is_absolute()
                and not path.is_symlink() and path.is_file() and path.stat().st_size == 2_740_937_888):
            return path
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        pass
    raise RuntimeError(f"Could not verify the shared model. Run kilix models install {ID} in a terminal.")


def check(cancel):
    if cancel is not None and cancel.is_set():
        raise Cancelled()


@contextmanager
def server(cancel):
    check(cancel)
    path = verified_model()
    check(cancel)
    with socket.socket() as probe:
        probe.bind((HOST, 0))
        port = probe.getsockname()[1]
    args = ["kilix", "llama", "serve", "--model-id", ID, "--model", str(path),
            "--ctx", str(CONTEXT), "--host", HOST, "--port", str(port)]
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 3600  # first launch may build the local runtime
            while time.monotonic() < deadline:
                check(cancel)
                if process.poll() is not None:
                    raise RuntimeError(f"llama.cpp stopped at startup. Check kilix llama doctor and {ID}.")
                conn = http.client.HTTPConnection(HOST, port, timeout=2)
                try:
                    conn.request("GET", "/v1/models")
                    response = conn.getresponse()
                    if response.status == 200:
                        data = json.load(response)["data"]
                        if len(data) == 1 and data[0]["id"] in (FILE, str(path), ID):
                            break
                        raise RuntimeError("The local server is serving a different model.")
                except (OSError, http.client.HTTPException):
                    pass
                finally:
                    conn.close()
                time.sleep(0.15)
            else:
                raise RuntimeError("Timed out starting the local llama.cpp server.")
            if process.poll() is not None:
                raise RuntimeError("The local llama.cpp server exited.")
            yield port
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


class Qwen:
    name = "Qwen3.5-4B Q4_K_M"
    architecture = "llama.cpp"

    def context_length(self):
        return CONTEXT, "llama.cpp context requested for Qwen3.5-4B"

    def chat(self, messages, *, max_tokens=256, on_text=None, cancel=None):
        if not 0 < max_tokens < CONTEXT:
            raise ValueError("Leave room for a prompt in the 32,768-token context.")
        body = {"model": ID, "messages": [{"role": m["role"], "content": text_of(m.get("content"))}
                                          for m in messages],
                "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}}
        started = time.monotonic()
        text, usage = "", {}
        with server(cancel) as port:
            conn = http.client.HTTPConnection(HOST, port, timeout=600)
            try:
                conn.request("POST", "/v1/chat/completions", json.dumps(body),
                             headers={"Content-Type": "application/json"})
                response = conn.getresponse()
                if response.status != 200:
                    raise RuntimeError(f"llama.cpp returned HTTP {response.status}.")
                for line in response:
                    check(cancel)
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    part = json.loads(data)
                    if part.get("error"):
                        raise RuntimeError(str(part["error"])[:300])
                    usage = part.get("usage") or usage
                    for choice in part.get("choices", []):
                        token = choice.get("delta", {}).get("content")
                        if token:
                            text += token
                            if on_text:
                                on_text(text)
                else:
                    raise RuntimeError("llama.cpp ended the reply early.")
            except http.client.HTTPException as error:
                raise RuntimeError("The local llama.cpp connection failed.") from error
            finally:
                conn.close()
        return Reply(text.strip(), time.monotonic() - started, usage.get("prompt_tokens", 0),
                     usage.get("completion_tokens", 0))
