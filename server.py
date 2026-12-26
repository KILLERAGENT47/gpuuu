#!/usr/bin/env python3
"""Minimal web chat/REPL interface for google-colab-cli + DeepSeek on Colab T4 GPU."""
import base64
import http.server
import json
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

PORT = int(os.environ.get("COLAB_CHAT_PORT", "8765"))
BASE_DIR = Path(__file__).resolve().parent
ALLOWED_MODELS = {"deepseek-r1:8b", "deepseek-r1:7b", "deepseek-r1:14b"}


def run_colab(args, timeout=120):
    env = os.environ.copy()
    env["PYTHON_KEYRING_BACKEND"] = "keyrings.alt.file.PlaintextKeyring"
    try:
        proc = subprocess.run(
            ["colab", *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = (proc.stdout or "") + (proc.stderr or "")
        return {"ok": proc.returncode == 0, "code": proc.returncode, "output": output.strip()}
    except subprocess.TimeoutExpired:
        return {"ok": False, "code": -1, "output": f"Command timed out after {timeout}s."}
    except Exception as exc:
        return {"ok": False, "code": -1, "output": str(exc)}


def exec_python_on_colab(code, session="", timeout=120):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_path = tmp.name
    try:
        args = ["exec", "-f", tmp_path, "--timeout", str(timeout)]
        if session:
            args += ["-s", session]
        return run_colab(args, timeout=timeout + 15)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


class ColabChatHandler(http.server.BaseHTTPRequestHandler):
    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            html = (BASE_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if self.path == "/api/status":
            usage = run_colab(["usage"], timeout=20)
            sessions = run_colab(["sessions"], timeout=20)
            self._send_json(200, {"usage": usage, "sessions": sessions})
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json(400, {"ok": False, "output": "Invalid JSON"})
            return

        if self.path == "/api/action":
            action = data.get("action", "")
            session = (data.get("session") or "").strip()
            if action == "new_t4":
                args = ["new", "--gpu", "T4"]
                if session:
                    args += ["-s", session]
                res = run_colab(args, timeout=120)
            elif action == "new_cpu":
                args = ["new"]
                if session:
                    args += ["-s", session]
                res = run_colab(args, timeout=120)
            elif action == "sessions":
                res = run_colab(["sessions"], timeout=20)
            elif action == "usage":
                res = run_colab(["usage"], timeout=20)
            elif action == "stop_all":
                res = run_colab(["stop", "--all"], timeout=30)
            else:
                res = {"ok": False, "output": f"Unknown action: {action}"}
            self._send_json(200, res)
            return

        if self.path == "/api/upload":
            filename = os.path.basename((data.get("filename") or "upload.bin").strip()) or "upload.bin"
            content_b64 = data.get("content_b64") or ""
            session = (data.get("session") or "").strip()
            try:
                raw_bytes = base64.b64decode(content_b64)
            except Exception as exc:
                self._send_json(400, {"ok": False, "output": f"Invalid base64: {exc}"})
                return
            with tempfile.TemporaryDirectory() as tmpdir:
                local_path = os.path.join(tmpdir, filename)
                with open(local_path, "wb") as f:
                    f.write(raw_bytes)
                args = ["upload", local_path]
                if session:
                    args += ["-s", session]
                res = run_colab(args, timeout=120)
            self._send_json(200, res)
            return

        if self.path == "/api/deepseek/setup":
            model = (data.get("model") or "deepseek-r1:8b").strip()
            if model not in ALLOWED_MODELS:
                self._send_json(400, {"ok": False, "output": f"Unsupported model: {model}"})
                return
            session = (data.get("session") or "").strip()

            # Ensure an active Colab session exists; if not, create a T4 GPU session.
            sess_check = run_colab(["sessions"], timeout=20)
            logs = []
            if "No active sessions" in sess_check.get("output", "") or not sess_check.get("ok"):
                args = ["new", "--gpu", "T4"]
                if session:
                    args += ["-s", session]
                created = run_colab(args, timeout=120)
                logs.append("[new T4 session]\n" + created.get("output", ""))
                if not created.get("ok"):
                    self._send_json(200, {"ok": False, "code": created.get("code", -1), "output": "\n".join(logs)})
                    return

            setup_code = f"""
import os, shutil, subprocess, time, urllib.request

def run(cmd):
    print(f"$ {{cmd}}", flush=True)
    p = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if p.stdout:
        print(p.stdout.strip(), flush=True)
    if p.stderr:
        print(p.stderr.strip(), flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({{p.returncode}}): {{cmd}}")

run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true")

if not shutil.which("ollama"):
    run("curl -fsSL https://ollama.com/install.sh | sh")

def ollama_up():
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False

if not ollama_up():
    subprocess.Popen(
        ["ollama", "serve"],
        stdout=open("/tmp/ollama.log", "w"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    for _ in range(30):
        if ollama_up():
            break
        time.sleep(1)
    else:
        raise RuntimeError("Ollama server failed to start")

run("ollama pull {model}")
print("DEEPSEEK_READY:{model}", flush=True)
"""
            res = exec_python_on_colab(setup_code, session=session, timeout=300)
            logs.append(res.get("output", ""))
            self._send_json(200, {
                "ok": res.get("ok", False) and f"DEEPSEEK_READY:{model}" in res.get("output", ""),
                "code": res.get("code", -1),
                "output": "\n\n".join(logs).strip(),
            })
            return

        if self.path == "/api/deepseek/chat":
            model = (data.get("model") or "deepseek-r1:8b").strip()
            if model not in ALLOWED_MODELS:
                self._send_json(400, {"ok": False, "output": f"Unsupported model: {model}"})
                return
            messages = data.get("messages") or []
            session = (data.get("session") or "").strip()
            if not messages:
                self._send_json(400, {"ok": False, "output": "No messages provided"})
                return

            payload_json = json.dumps({"model": model, "messages": messages, "stream": False})
            chat_code = f"""
import json, urllib.request

payload = {payload_json!r}.encode("utf-8")
req = urllib.request.Request(
    "http://127.0.0.1:11434/api/chat",
    data=payload,
    headers={{"Content-Type": "application/json"}},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        print("__CHAT_JSON__" + json.dumps({{"ok": True, "reply": data.get("message", {{}}).get("content", "")}}))
except Exception as e:
    print("__CHAT_JSON__" + json.dumps({{"ok": False, "output": str(e)}}))
"""
            res = exec_python_on_colab(chat_code, session=session, timeout=190)
            raw_out = res.get("output", "")
            for line in raw_out.splitlines():
                if line.startswith("__CHAT_JSON__"):
                    try:
                        parsed = json.loads(line[len("__CHAT_JSON__"):])
                        self._send_json(200, parsed)
                        return
                    except Exception:
                        pass
            self._send_json(200, {"ok": False, "output": raw_out or "No response from Colab"})
            return

        if self.path == "/api/chat":
            message = (data.get("message") or "").strip()
            mode = data.get("mode", "python")
            session = (data.get("session") or "").strip()

            if not message:
                self._send_json(400, {"ok": False, "output": "Empty message"})
                return

            if message.startswith("/") or mode == "cli":
                cmd_text = message.lstrip("/")
                if cmd_text.startswith("colab "):
                    cmd_text = cmd_text[len("colab "):]
                try:
                    parts = shlex.split(cmd_text)
                except ValueError as e:
                    self._send_json(200, {"ok": False, "output": f"Parse error: {e}"})
                    return
                res = run_colab(parts, timeout=120)
                self._send_json(200, res)
                return

            if message.startswith("!") or mode == "shell":
                shell_cmd = message[1:].strip() if message.startswith("!") else message
                code = f"import subprocess\nr = subprocess.run({shell_cmd!r}, shell=True, text=True, capture_output=True)\nprint(r.stdout, end='')\nif r.stderr: print(r.stderr, end='')"
            else:
                code = message

            res = exec_python_on_colab(code, session=session, timeout=120)
            self._send_json(200, res)
            return

        self._send_json(404, {"error": "Not found"})

    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    server = http.server.ThreadingHTTPServer(("0.0.0.0", PORT), ColabChatHandler)
    print(f"Colab Chat UI listening on http://localhost:{PORT}", flush=True)
    server.serve_forever()
