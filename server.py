#!/usr/bin/env python3
"""Web server for google-colab-cli: multi-account profiles, Ask & Coding, Image, Audio, and Video on T4 GPU."""
import base64
import http.server
import json
import mimetypes
import os
import re
import shlex
import sqlite3
import subprocess
import tempfile
import threading
import time
import urllib.parse
import uuid
from pathlib import Path

PORT = int(os.environ.get("COLAB_CHAT_PORT", "8765"))
BASE_DIR = Path(__file__).resolve().parent
PROFILES_DIR = Path.home() / ".colab-chat-profiles"
OUTPUTS_DIR = BASE_DIR / "outputs"
SWARM_DB = BASE_DIR / "swarm.db"
SWARM_TOKEN = os.environ.get("SWARM_TOKEN", "")
SWARM_LOCK = threading.Lock()
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
PROFILES_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_MODELS = {
    "deepseek-r1:8b",
    "deepseek-r1:7b",
    "deepseek-r1:14b",
    "qwen2.5-coder:14b",
    "qwen2.5-coder:7b",
    "deepseek-coder-v2:16b",
}

# Pending OAuth processes keyed by profile name
PENDING_OAUTH = {}


def init_swarm_db():
    with sqlite3.connect(SWARM_DB) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS swarm_tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                goal TEXT,
                prompt TEXT NOT NULL,
                model TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                worker_id TEXT DEFAULT '',
                result TEXT DEFAULT '',
                lease_until REAL DEFAULT 0,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS swarm_workers (
                worker_id TEXT PRIMARY KEY,
                last_seen REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'idle'
            )"""
        )


init_swarm_db()


def safe_profile(name):
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", (name or "default").strip())
    return cleaned or "default"


def profile_env_and_args(profile):
    env = os.environ.copy()
    env["PYTHON_KEYRING_BACKEND"] = "keyrings.alt.file.PlaintextKeyring"
    extra_args = []
    if profile != "default":
        pdir = PROFILES_DIR / profile
        data_dir = pdir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        env["XDG_DATA_HOME"] = str(data_dir)
        extra_args = ["--config", str(pdir / "colab-config.json")]
    return env, extra_args


def run_colab(args, profile="default", timeout=120):
    env, extra = profile_env_and_args(safe_profile(profile))
    try:
        proc = subprocess.run(
            ["colab", *extra, *args],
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


def exec_python_on_colab(code, profile="default", session="", timeout=120):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_path = tmp.name
    try:
        args = ["exec", "-f", tmp_path, "--timeout", str(timeout)]
        if session:
            args += ["-s", session]
        return run_colab(args, profile=profile, timeout=timeout + 15)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def ensure_t4_session(profile="default", session=""):
    sess_check = run_colab(["sessions"], profile=profile, timeout=20)
    if "No active sessions" in sess_check.get("output", "") or not sess_check.get("ok"):
        args = ["new", "--gpu", "T4"]
        if session:
            args += ["-s", session]
        return run_colab(args, profile=profile, timeout=120)
    return {"ok": True, "output": sess_check.get("output", "")}


def list_profiles():
    names = ["default"]
    if PROFILES_DIR.exists():
        for p in sorted(PROFILES_DIR.iterdir()):
            if p.is_dir() and p.name != "default":
                names.append(p.name)
    return names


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

        if self.path.startswith("/outputs/"):
            fname = os.path.basename(self.path[len("/outputs/"):])
            fpath = OUTPUTS_DIR / fname
            if not fpath.is_file():
                self._send_json(404, {"error": "File not found"})
                return
            ctype, _ = mimetypes.guess_type(str(fpath))
            data = fpath.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if self.path == "/api/profiles":
            self._send_json(200, {"profiles": list_profiles()})
            return

        if self.path.startswith("/api/status"):
            profile = "default"
            if "profile=" in self.path:
                profile = safe_profile(self.path.split("profile=", 1)[1].split("&", 1)[0])
            usage = run_colab(["usage"], profile=profile, timeout=20)
            sessions = run_colab(["sessions"], profile=profile, timeout=20)
            self._send_json(200, {"profile": profile, "usage": usage, "sessions": sessions})
            return

        if self.path == "/worker.py":
            data = (BASE_DIR / "worker.py").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/x-python; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if self.path == "/api/swarm/state":
            now = time.time()
            with SWARM_LOCK, sqlite3.connect(SWARM_DB) as conn:
                conn.row_factory = sqlite3.Row
                conn.execute(
                    "UPDATE swarm_tasks SET status='pending', worker_id='', lease_until=0, updated_at=? WHERE status='running' AND lease_until < ?",
                    (now, now),
                )
                tasks = [dict(r) for r in conn.execute("SELECT * FROM swarm_tasks ORDER BY id DESC LIMIT 50").fetchall()]
                workers = [dict(r) for r in conn.execute("SELECT * FROM swarm_workers ORDER BY last_seen DESC").fetchall()]
            for w in workers:
                w["online"] = (now - w["last_seen"]) < 30
            self._send_json(200, {"tasks": tasks, "workers": workers})
            return

        if self.path.startswith("/api/swarm/next"):
            if SWARM_TOKEN and self.headers.get("X-Worker-Token", "") != SWARM_TOKEN:
                self._send_json(401, {"error": "Invalid worker token"})
                return
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            worker_id = (qs.get("worker_id") or ["worker"])[0][:64]
            now = time.time()
            with SWARM_LOCK, sqlite3.connect(SWARM_DB) as conn:
                conn.row_factory = sqlite3.Row
                conn.execute(
                    "UPDATE swarm_tasks SET status='pending', worker_id='', lease_until=0, updated_at=? WHERE status='running' AND lease_until < ?",
                    (now, now),
                )
                row = conn.execute("SELECT * FROM swarm_tasks WHERE status='pending' ORDER BY id ASC LIMIT 1").fetchone()
                if row:
                    conn.execute(
                        "UPDATE swarm_tasks SET status='running', worker_id=?, lease_until=?, updated_at=? WHERE id=?",
                        (worker_id, now + 120, now, row["id"]),
                    )
                    conn.execute(
                        "INSERT INTO swarm_workers (worker_id, last_seen, status) VALUES (?, ?, 'running') ON CONFLICT(worker_id) DO UPDATE SET last_seen=excluded.last_seen, status='running'",
                        (worker_id, now),
                    )
                    task = dict(row)
                    task["status"] = "running"
                    task["worker_id"] = worker_id
                else:
                    conn.execute(
                        "INSERT INTO swarm_workers (worker_id, last_seen, status) VALUES (?, ?, 'idle') ON CONFLICT(worker_id) DO UPDATE SET last_seen=excluded.last_seen, status='idle'",
                        (worker_id, now),
                    )
                    task = None
            self._send_json(200, {"task": task})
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

        profile = safe_profile(data.get("profile", "default"))
        session = (data.get("session") or "").strip()

        if self.path == "/api/swarm/dispatch":
            goal = (data.get("goal") or "").strip()
            model = (data.get("model") or "qwen2.5-coder:14b").strip()
            if model not in ALLOWED_MODELS:
                model = "qwen2.5-coder:14b"
            subtasks = [s.strip() for s in (data.get("subtasks") or []) if isinstance(s, str) and s.strip()]
            if not subtasks and goal:
                subtasks = [line.strip() for line in goal.splitlines() if line.strip()]
            if not subtasks:
                self._send_json(400, {"ok": False, "output": "No tasks provided"})
                return
            now = time.time()
            created_ids = []
            with SWARM_LOCK, sqlite3.connect(SWARM_DB) as conn:
                for p in subtasks:
                    cur = conn.execute(
                        "INSERT INTO swarm_tasks (goal, prompt, model, status, created_at, updated_at) VALUES (?, ?, ?, 'pending', ?, ?)",
                        (goal, p, model, now, now),
                    )
                    created_ids.append(cur.lastrowid)
            self._send_json(200, {"ok": True, "created_ids": created_ids, "count": len(created_ids)})
            return

        if self.path == "/api/swarm/result":
            if SWARM_TOKEN and self.headers.get("X-Worker-Token", "") != SWARM_TOKEN:
                self._send_json(401, {"ok": False, "output": "Invalid worker token"})
                return
            task_id = data.get("task_id")
            worker_id = (data.get("worker_id") or "")[:64]
            status = data.get("status") if data.get("status") in ("done", "failed") else "done"
            result = data.get("result") or ""
            now = time.time()
            with SWARM_LOCK, sqlite3.connect(SWARM_DB) as conn:
                conn.execute(
                    "UPDATE swarm_tasks SET status=?, worker_id=?, result=?, lease_until=0, updated_at=? WHERE id=?",
                    (status, worker_id, result, now, task_id),
                )
                if worker_id:
                    conn.execute(
                        "INSERT INTO swarm_workers (worker_id, last_seen, status) VALUES (?, ?, 'idle') ON CONFLICT(worker_id) DO UPDATE SET last_seen=excluded.last_seen, status='idle'",
                        (worker_id, now),
                    )
            self._send_json(200, {"ok": True})
            return

        if self.path == "/api/swarm/clear":
            with SWARM_LOCK, sqlite3.connect(SWARM_DB) as conn:
                conn.execute("DELETE FROM swarm_tasks")
            self._send_json(200, {"ok": True})
            return

        if self.path == "/api/profiles/login":
            if profile in PENDING_OAUTH:
                try:
                    PENDING_OAUTH[profile].kill()
                except Exception:
                    pass
            env, extra = profile_env_and_args(profile)
            proc = subprocess.Popen(
                ["colab", *extra, "--auth=oauth2", "usage"],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            PENDING_OAUTH[profile] = proc
            url_found = ""
            lines = []
            deadline = time.time() + 10
            while time.time() < deadline:
                line = proc.stdout.readline()
                if not line:
                    if proc.poll() is not None:
                        break
                    continue
                lines.append(line.strip())
                m = re.search(r"https://accounts\.google\.com/\S+", line)
                if m:
                    url_found = m.group(0)
                    break
                if "Current balance:" in line:
                    # Already logged in!
                    PENDING_OAUTH.pop(profile, None)
                    self._send_json(200, {"ok": True, "already_logged_in": True, "output": "\n".join(lines)})
                    return
            self._send_json(200, {"ok": bool(url_found), "url": url_found, "output": "\n".join(lines)})
            return

        if self.path == "/api/profiles/code":
            code = (data.get("code") or "").strip()
            proc = PENDING_OAUTH.get(profile)
            if not proc or proc.poll() is not None:
                self._send_json(400, {"ok": False, "output": "No active login flow for this profile. Click Add / Login first."})
                return
            try:
                out, _ = proc.communicate(input=code + "\n", timeout=30)
                PENDING_OAUTH.pop(profile, None)
                self._send_json(200, {"ok": proc.returncode == 0, "output": (out or "").strip()})
            except Exception as exc:
                self._send_json(500, {"ok": False, "output": str(exc)})
            return

        if self.path == "/api/action":
            action = data.get("action", "")
            if action == "new_t4":
                args = ["new", "--gpu", "T4"] + (["-s", session] if session else [])
                res = run_colab(args, profile=profile, timeout=120)
            elif action == "new_cpu":
                args = ["new"] + (["-s", session] if session else [])
                res = run_colab(args, profile=profile, timeout=120)
            elif action == "sessions":
                res = run_colab(["sessions"], profile=profile, timeout=20)
            elif action == "usage":
                res = run_colab(["usage"], profile=profile, timeout=20)
            elif action == "stop_all":
                res = run_colab(["stop", "--all"], profile=profile, timeout=30)
            else:
                res = {"ok": False, "output": f"Unknown action: {action}"}
            self._send_json(200, res)
            return

        if self.path == "/api/upload":
            filename = os.path.basename((data.get("filename") or "upload.bin").strip()) or "upload.bin"
            content_b64 = data.get("content_b64") or ""
            try:
                raw_bytes = base64.b64decode(content_b64)
            except Exception as exc:
                self._send_json(400, {"ok": False, "output": f"Invalid base64: {exc}"})
                return
            with tempfile.TemporaryDirectory() as tmpdir:
                local_path = os.path.join(tmpdir, filename)
                with open(local_path, "wb") as f:
                    f.write(raw_bytes)
                args = ["upload", local_path] + (["-s", session] if session else [])
                res = run_colab(args, profile=profile, timeout=120)
            self._send_json(200, res)
            return

        if self.path == "/api/deepseek/setup":
            model = (data.get("model") or "qwen2.5-coder:14b").strip()
            if model not in ALLOWED_MODELS:
                self._send_json(400, {"ok": False, "output": f"Unsupported model: {model}"})
                return
            ensured = ensure_t4_session(profile=profile, session=session)
            if not ensured.get("ok"):
                self._send_json(200, ensured)
                return

            setup_code = f"""
import shutil, subprocess, time, urllib.request

def run(cmd):
    print(f"$ {{cmd}}", flush=True)
    p = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if p.stdout: print(p.stdout.strip(), flush=True)
    if p.stderr: print(p.stderr.strip(), flush=True)
    if p.returncode != 0: raise RuntimeError(f"Command failed ({{p.returncode}}): {{cmd}}")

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
    subprocess.Popen(["ollama", "serve"], stdout=open("/tmp/ollama.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(30):
        if ollama_up(): break
        time.sleep(1)
    else:
        raise RuntimeError("Ollama server failed to start")

run("ollama pull {model}")
print("MODEL_READY:{model}", flush=True)
"""
            res = exec_python_on_colab(setup_code, profile=profile, session=session, timeout=300)
            self._send_json(200, {
                "ok": res.get("ok", False) and f"MODEL_READY:{model}" in res.get("output", ""),
                "code": res.get("code", -1),
                "output": res.get("output", ""),
            })
            return

        if self.path == "/api/deepseek/chat":
            model = (data.get("model") or "qwen2.5-coder:14b").strip()
            if model not in ALLOWED_MODELS:
                self._send_json(400, {"ok": False, "output": f"Unsupported model: {model}"})
                return
            messages = data.get("messages") or []
            if not messages:
                self._send_json(400, {"ok": False, "output": "No messages provided"})
                return

            payload_json = json.dumps({"model": model, "messages": messages, "stream": False})
            chat_code = f"""
import json, urllib.request
payload = {payload_json!r}.encode("utf-8")
req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=payload, headers={{"Content-Type": "application/json"}}, method="POST")
try:
    with urllib.request.urlopen(req, timeout=180) as resp:
        d = json.loads(resp.read().decode("utf-8"))
        print("__CHAT_JSON__" + json.dumps({{"ok": True, "reply": d.get("message", {{}}).get("content", "")}}))
except Exception as e:
    print("__CHAT_JSON__" + json.dumps({{"ok": False, "output": str(e)}}))
"""
            res = exec_python_on_colab(chat_code, profile=profile, session=session, timeout=190)
            for line in res.get("output", "").splitlines():
                if line.startswith("__CHAT_JSON__"):
                    try:
                        self._send_json(200, json.loads(line[len("__CHAT_JSON__"):]))
                        return
                    except Exception:
                        pass
            self._send_json(200, {"ok": False, "output": res.get("output", "") or "No response from Colab"})
            return

        if self.path == "/api/media/image":
            prompt = (data.get("prompt") or "").strip()
            if not prompt:
                self._send_json(400, {"ok": False, "output": "Prompt is required"})
                return
            ensured = ensure_t4_session(profile=profile, session=session)
            if not ensured.get("ok"):
                self._send_json(200, ensured)
                return

            remote_file = "/tmp/colab_out.png"
            code = f"""
import subprocess, sys
try:
    import diffusers, accelerate
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "diffusers", "transformers", "accelerate", "safetensors"])
import torch
from diffusers import StableDiffusionXLPipeline, EulerDiscreteScheduler
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

base = "stabilityai/stable-diffusion-xl-base-1.0"
repo = "ByteDance/SDXL-Lightning"
ckpt = "sdxl_lightning_4step_unet.safetensors"
pipe = StableDiffusionXLPipeline.from_pretrained(base, torch_dtype=torch.float16, variant="fp16").to("cuda")
pipe.unet.load_state_dict(load_file(hf_hub_download(repo, ckpt), device="cuda"))
pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
img = pipe({prompt!r}, num_inference_steps=4, guidance_scale=0).images[0]
img.save({remote_file!r})
print("MEDIA_READY", flush=True)
"""
            res = exec_python_on_colab(code, profile=profile, session=session, timeout=300)
            if not res.get("ok") or "MEDIA_READY" not in res.get("output", ""):
                self._send_json(200, {"ok": False, "output": res.get("output", "Image generation failed")})
                return
            local_name = f"img_{uuid.uuid4().hex[:8]}.png"
            dl = run_colab(["download", remote_file, str(OUTPUTS_DIR / local_name)] + (["-s", session] if session else []), profile=profile, timeout=60)
            if not dl.get("ok"):
                self._send_json(200, {"ok": False, "output": dl.get("output", "Download failed")})
                return
            self._send_json(200, {"ok": True, "url": f"/outputs/{local_name}", "output": f"Generated with SDXL-Lightning on T4 ({profile})"})
            return

        if self.path == "/api/media/audio":
            prompt = (data.get("prompt") or "").strip()
            if not prompt:
                self._send_json(400, {"ok": False, "output": "Prompt is required"})
                return
            ensured = ensure_t4_session(profile=profile, session=session)
            if not ensured.get("ok"):
                self._send_json(200, ensured)
                return

            remote_file = "/tmp/colab_out.wav"
            code = f"""
import subprocess, sys
try:
    import scipy, transformers
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers", "scipy", "accelerate"])
import scipy.io.wavfile, torch
from transformers import pipeline
synth = pipeline("text-to-audio", "facebook/musicgen-small", device=0, torch_dtype=torch.float16)
music = synth({prompt!r}, forward_params={{"do_sample": True, "max_new_tokens": 256}})
scipy.io.wavfile.write({remote_file!r}, rate=music["sampling_rate"], data=music["audio"])
print("MEDIA_READY", flush=True)
"""
            res = exec_python_on_colab(code, profile=profile, session=session, timeout=300)
            if not res.get("ok") or "MEDIA_READY" not in res.get("output", ""):
                self._send_json(200, {"ok": False, "output": res.get("output", "Audio generation failed")})
                return
            local_name = f"audio_{uuid.uuid4().hex[:8]}.wav"
            dl = run_colab(["download", remote_file, str(OUTPUTS_DIR / local_name)] + (["-s", session] if session else []), profile=profile, timeout=60)
            if not dl.get("ok"):
                self._send_json(200, {"ok": False, "output": dl.get("output", "Download failed")})
                return
            self._send_json(200, {"ok": True, "url": f"/outputs/{local_name}", "output": f"Generated with MusicGen-Small on T4 ({profile})"})
            return

        if self.path == "/api/media/video":
            prompt = (data.get("prompt") or "").strip()
            if not prompt:
                self._send_json(400, {"ok": False, "output": "Prompt is required"})
                return
            ensured = ensure_t4_session(profile=profile, session=session)
            if not ensured.get("ok"):
                self._send_json(200, ensured)
                return

            remote_file = "/tmp/colab_out.mp4"
            code = f"""
import subprocess, sys
try:
    import diffusers, imageio
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "diffusers", "transformers", "accelerate", "imageio[ffmpeg]"])
import torch
from diffusers import DiffusionPipeline
from diffusers.utils import export_to_video
pipe = DiffusionPipeline.from_pretrained("damo-vilab/text-to-video-ms-1.7b", torch_dtype=torch.float16, variant="fp16").to("cuda")
pipe.enable_model_cpu_offload()
frames = pipe({prompt!r}, num_inference_steps=20, num_frames=16).frames[0]
export_to_video(frames, {remote_file!r}, fps=8)
print("MEDIA_READY", flush=True)
"""
            res = exec_python_on_colab(code, profile=profile, session=session, timeout=360)
            if not res.get("ok") or "MEDIA_READY" not in res.get("output", ""):
                self._send_json(200, {"ok": False, "output": res.get("output", "Video generation failed")})
                return
            local_name = f"video_{uuid.uuid4().hex[:8]}.mp4"
            dl = run_colab(["download", remote_file, str(OUTPUTS_DIR / local_name)] + (["-s", session] if session else []), profile=profile, timeout=90)
            if not dl.get("ok"):
                self._send_json(200, {"ok": False, "output": dl.get("output", "Download failed")})
                return
            self._send_json(200, {"ok": True, "url": f"/outputs/{local_name}", "output": f"Generated with Text-to-Video 1.7B on T4 ({profile})"})
            return

        if self.path == "/api/chat":
            message = (data.get("message") or "").strip()
            mode = data.get("mode", "python")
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
                self._send_json(200, run_colab(parts, profile=profile, timeout=120))
                return
            if message.startswith("!") or mode == "shell":
                shell_cmd = message[1:].strip() if message.startswith("!") else message
                code = f"import subprocess\nr = subprocess.run({shell_cmd!r}, shell=True, text=True, capture_output=True)\nprint(r.stdout, end='')\nif r.stderr: print(r.stderr, end='')"
            else:
                code = message
            self._send_json(200, exec_python_on_colab(code, profile=profile, session=session, timeout=120))
            return

        self._send_json(404, {"error": "Not found"})

    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    server = http.server.ThreadingHTTPServer(("0.0.0.0", PORT), ColabChatHandler)
    print(f"Colab Studio listening on http://localhost:{PORT}", flush=True)
    server.serve_forever()
