#!/usr/bin/env python3
"""Web server for gpuuu: auth/RBAC, multi-account Colab profiles, async media/LLM jobs, swarm hub, and optional external OpenAI-compatible backend."""
import base64
import concurrent.futures
import configparser
import contextlib
import gzip
import hashlib
import hmac
import http.client
import http.cookies
import http.server
import ipaddress
import json
import mimetypes
import os
import queue
import random
import re
import secrets
import shlex
import shutil
import signal
import socket
import sqlite3
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

HOST = os.environ.get("GPUUU_HOST", "127.0.0.1")
PORT = int(os.environ.get("COLAB_CHAT_PORT", os.environ.get("PORT", "8765")))
BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("GPUUU_DATA_DIR", "")) if os.environ.get("GPUUU_DATA_DIR") else None
PROFILES_DIR = (DATA_ROOT / "profiles") if DATA_ROOT else (Path.home() / ".colab-chat-profiles")
OUTPUTS_DIR = (DATA_ROOT / "outputs") if DATA_ROOT else (BASE_DIR / "outputs")
BACKUPS_DIR = (DATA_ROOT / "backups") if DATA_ROOT else (BASE_DIR / "backups")
SWARM_DB = (DATA_ROOT / "swarm.db") if DATA_ROOT else (BASE_DIR / "swarm.db")
CHAT_DB = (DATA_ROOT / "chats.db") if DATA_ROOT else (BASE_DIR / "chats.db")

SWARM_TOKEN = os.environ.get("SWARM_TOKEN", "")
GPUUU_API_KEY = os.environ.get("GPUUU_API_KEY", "")
GPUUU_SECRET_KEY = os.environ.get("GPUUU_SECRET_KEY", "")
GPUUU_SECURE_COOKIES = os.environ.get("GPUUU_SECURE_COOKIES", "0") == "1"
GPUUU_DISABLE_REGISTER = os.environ.get("GPUUU_DISABLE_REGISTER", "1") == "1"
GPUUU_ALLOW_BOOTSTRAP = os.environ.get("GPUUU_ALLOW_BOOTSTRAP", "0") == "1"
GPUUU_ALLOWED_ORIGINS = {o.strip().rstrip("/") for o in os.environ.get("GPUUU_ALLOWED_ORIGINS", "").split(",") if o.strip()}
EXTERNAL_LLM_BASE_URL = os.environ.get("EXTERNAL_LLM_BASE_URL", "").strip().rstrip("/")
EXTERNAL_LLM_API_KEY = os.environ.get("EXTERNAL_LLM_API_KEY", "").strip()

MAX_BODY_BYTES = int(os.environ.get("GPUUU_MAX_BODY_BYTES", str(15 * 1024 * 1024)))
MAX_AUTH_BODY_BYTES = 8192
MAX_CONCURRENT_REQUESTS = int(os.environ.get("GPUUU_MAX_CONCURRENCY", "64"))
MAX_BG_WORKERS = int(os.environ.get("GPUUU_BG_WORKERS", "4"))
SESSION_LEASE_TTL = 300
AUTH_SESSION_IDLE_TTL = 2 * 3600
AUTH_SESSION_ABS_TTL = 24 * 3600
JOB_TTL = 24 * 3600
BACKUP_KEEP = 7
SPECS_CACHE_TTL = 60
OUTPUTS_CACHE_TTL = 2.0
START_TIME = time.time()

KEYRING_SERVICE = "google-colab-cli"
KEYRING_USER = "oauth_token"
SAFE_MEDIA_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".wav", ".mp3", ".ogg", ".mp4", ".webm"}
ALLOWED_ASPECTS = {"1:1": (1024, 1024), "16:9": (1344, 768), "9:16": (768, 1344)}
ALLOWED_IMG_MODELS = {"sdxl-lightning", "realvis-xl", "pony-v6-xl", "animagine-xl", "juggernaut-xl", "flux-schnell"}
ALLOWED_AUDIO_MODELS = {"kokoro-82m", "musicgen-small", "stable-audio-open"}
ALLOWED_VIDEO_MODELS = {"cogvideox-2b", "text-to-video-1.7b"}
ALLOWED_MODELS = {
    "batiai/nemotron-cascade-3",
    "nemotron-3-nano",
    "qwen2.5-coder:14b",
    "qwen2.5-coder:7b",
    "deepseek-coder-v2:16b",
    "qwen3:14b",
    "deepseek-r1:14b",
    "deepseek-r1:8b",
    "gemma3:12b",
    "qwen2.5vl:7b",
    "dolphin3",
    "huihui_ai/qwen2.5-abliterated:14b",
}
USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")
COOKIE_NAME = "__Host-gpuuu_session" if GPUUU_SECURE_COOKIES else "gpuuu_session"
CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")

SWARM_LOCK = threading.Lock()
CHAT_LOCK = threading.Lock()
PENDING_OAUTH = {}
PENDING_OAUTH_LOCK = threading.Lock()
SPECS_CACHE = {}
SPECS_CACHE_LOCK = threading.Lock()
OUTPUTS_CACHE = {"ts": 0.0, "files": []}
OUTPUTS_CACHE_LOCK = threading.Lock()
HTML_CACHE = {"mtime_ns": 0, "data": b""}
WORKER_CACHE = {"mtime_ns": 0, "data": b""}
CACHE_LOCK = threading.Lock()
BG_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=MAX_BG_WORKERS, thread_name_prefix="gpuuu-job")

for _d in (OUTPUTS_DIR, PROFILES_DIR, BACKUPS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ---------- Structured Logging ----------
def log_json(level, event, **fields):
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "level": level, "event": event, **fields}
    print(json.dumps(rec, default=str), flush=True)


# ---------- Secrets & Crypto ----------
_FERNET_INSTANCE = None
_FERNET_LOCK = threading.Lock()


def _get_fernet():
    global _FERNET_INSTANCE
    with _FERNET_LOCK:
        if _FERNET_INSTANCE is not None:
            return _FERNET_INSTANCE
        if GPUUU_SECRET_KEY:
            raw = hashlib.sha256(GPUUU_SECRET_KEY.encode("utf-8")).digest()
            key = base64.urlsafe_b64encode(raw)
        else:
            # shortcut: local auto-key beside profiles when GPUUU_SECRET_KEY unset; set env var in production
            kf = PROFILES_DIR / ".secret.key"
            if kf.is_file():
                key = kf.read_bytes().strip()
            else:
                key = Fernet.generate_key()
                kf.write_bytes(key)
                try:
                    os.chmod(kf, 0o600)
                except OSError:
                    pass
        _FERNET_INSTANCE = Fernet(key)
        return _FERNET_INSTANCE


def encrypt_secret(plaintext):
    token = _get_fernet().encrypt(plaintext.encode("utf-8")).decode("ascii")
    return "enc:v1:" + token


def decrypt_secret(stored):
    if not stored:
        return ""
    if stored.startswith("enc:v1:"):
        try:
            return _get_fernet().decrypt(stored[len("enc:v1:"):].encode("ascii")).decode("utf-8")
        except (InvalidToken, ValueError):
            log_json("error", "secret_decrypt_failed")
            return ""
    return stored


def hash_password(password):
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return f"scrypt$16384$8$1${base64.b64encode(salt).decode('ascii')}${base64.b64encode(dk).decode('ascii')}"


def verify_password(password, stored):
    try:
        algo, n_s, r_s, p_s, salt_b64, dk_b64 = stored.split("$")
        if algo != "scrypt":
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(dk_b64)
        dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=int(n_s), r=int(r_s), p=int(p_s), dklen=len(expected))
        return hmac.compare_digest(dk, expected)
    except Exception:
        return False


def hash_token(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# ---------- Rate Limiting & Circuit Breaker ----------
class RateLimiter:
    def __init__(self):
        self._lock = threading.Lock()
        self._buckets = {}
        self._last_prune = time.time()

    def allow(self, key, limit, window_s=60):
        now = time.time()
        with self._lock:
            if now - self._last_prune > 120:
                cutoff = now - 300
                stale = [k for k, q in self._buckets.items() if not q or q[-1] < cutoff]
                for k in stale:
                    self._buckets.pop(k, None)
                self._last_prune = now
            q = self._buckets.setdefault(key, deque())
            while q and (now - q[0]) >= window_s:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(window_s - (now - q[0])) + 1)
                return False, retry_after
            q.append(now)
            return True, 0


RATE_LIMITER = RateLimiter()


class CircuitBreaker:
    def __init__(self, failure_threshold=3, cooldown_s=30):
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at = 0.0
        self._probing = False

    def allow(self):
        with self._lock:
            if self._opened_at == 0.0:
                return True
            if (time.time() - self._opened_at) >= self.cooldown_s and not self._probing:
                self._probing = True
                return True
            return False

    def record_success(self):
        with self._lock:
            self._failures = 0
            self._opened_at = 0.0
            self._probing = False

    def record_failure(self):
        with self._lock:
            self._failures += 1
            self._probing = False
            if self._failures >= self.failure_threshold:
                self._opened_at = time.time()


LLM_BREAKER = CircuitBreaker(failure_threshold=3, cooldown_s=30)


def retry_call(fn, attempts=3, base_delay=0.4, max_delay=3.0, retry_on=(OSError, TimeoutError, urllib.error.URLError)):
    last_exc = None
    for idx in range(attempts):
        try:
            return fn()
        except retry_on as exc:
            last_exc = exc
            if idx == attempts - 1:
                raise
            delay = min(max_delay, base_delay * (2 ** idx)) + random.uniform(0, 0.2)
            time.sleep(delay)
    raise last_exc


# ---------- SQLite Helpers, Schema & Backups ----------
@contextlib.contextmanager
def db_conn(path):
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA foreign_keys=ON")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _ensure_column(conn, table, column, ddl):
    cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


def init_chat_db():
    with CHAT_LOCK, db_conn(CHAT_DB) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('admin','editor','viewer')),
                created_at REAL NOT NULL
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS auth_sessions (
                token_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                csrf_token TEXT NOT NULL,
                created_at REAL NOT NULL,
                last_seen REAL NOT NULL,
                expires_at REAL NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                profile TEXT DEFAULT 'default',
                model TEXT DEFAULT '',
                owner_id TEXT DEFAULT '',
                updated_at REAL NOT NULL
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conv_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                badge TEXT DEFAULT '',
                is_err INTEGER DEFAULT 0,
                media_json TEXT DEFAULT '',
                sources_json TEXT DEFAULT '',
                created_at REAL NOT NULL
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                owner_id TEXT NOT NULL DEFAULT '',
                ok INTEGER NOT NULL DEFAULT 0,
                done INTEGER NOT NULL DEFAULT 0,
                percent INTEGER NOT NULL DEFAULT 0,
                stage TEXT NOT NULL DEFAULT '',
                url TEXT NOT NULL DEFAULT '',
                output TEXT NOT NULL DEFAULT '',
                meta_json TEXT NOT NULL DEFAULT '{}',
                started_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                expires_at REAL NOT NULL
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS session_locks (
                lock_key TEXT PRIMARY KEY,
                owner TEXT NOT NULL,
                busy INTEGER NOT NULL DEFAULT 0,
                expires_at REAL NOT NULL
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS colab_profiles (
                name TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL DEFAULT '',
                shared_pool INTEGER NOT NULL DEFAULT 0,
                enabled INTEGER NOT NULL DEFAULT 1,
                created_at REAL NOT NULL
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS output_files (
                filename TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL
            )"""
        )
        # Additive migrations for existing DBs
        _ensure_column(conn, "conversations", "owner_id", "TEXT DEFAULT ''")
        _ensure_column(conn, "chat_messages", "media_json", "TEXT DEFAULT ''")
        _ensure_column(conn, "chat_messages", "sources_json", "TEXT DEFAULT ''")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_conversations_owner_updated ON conversations(owner_id, updated_at DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_messages_conv_id ON chat_messages(conv_id, id ASC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_auth_sessions_expires ON auth_sessions(expires_at)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_kind_expires ON jobs(kind, expires_at)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_colab_profiles_owner ON colab_profiles(owner_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_output_files_owner ON output_files(owner_id)")
        # Optional admin bootstrap via env vars
        admin_pass = os.environ.get("GPUUU_ADMIN_PASS", "")
        if admin_pass:
            admin_user = os.environ.get("GPUUU_ADMIN_USER", "admin").strip()
            if USERNAME_RE.match(admin_user):
                existing = conn.execute("SELECT id FROM users WHERE username=?", (admin_user,)).fetchone()
                if not existing:
                    conn.execute(
                        "INSERT INTO users (id, username, password_hash, role, created_at) VALUES (?, ?, ?, 'admin', ?)",
                        (uuid.uuid4().hex[:12], admin_user, hash_password(admin_pass), time.time()),
                    )
                    log_json("info", "bootstrap_admin_created", username=admin_user)


def init_swarm_db():
    with SWARM_LOCK, db_conn(SWARM_DB) as conn:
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
        _ensure_column(conn, "swarm_tasks", "owner_id", "TEXT DEFAULT ''")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_swarm_tasks_status_lease ON swarm_tasks(status, lease_until)")


def prune_stale_state():
    now = time.time()
    with CHAT_LOCK, db_conn(CHAT_DB) as conn:
        conn.execute("DELETE FROM auth_sessions WHERE expires_at < ? OR last_seen < ?", (now, now - AUTH_SESSION_IDLE_TTL))
        conn.execute("DELETE FROM jobs WHERE expires_at < ?", (now,))
        conn.execute("DELETE FROM session_locks WHERE busy = 0 AND expires_at < ?", (now,))


def backup_dbs(dest_dir=None, keep=BACKUP_KEEP):
    target_dir = Path(dest_dir) if dest_dir else BACKUPS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(target_dir, 0o700)
    except OSError:
        pass
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    created = []
    for label, src_path, lock in (("chats", CHAT_DB, CHAT_LOCK), ("swarm", SWARM_DB, SWARM_LOCK)):
        if not src_path.is_file():
            continue
        out_path = target_dir / f"{label}_{stamp}.db"
        with lock, contextlib.closing(sqlite3.connect(str(src_path), timeout=10.0)) as src_conn, contextlib.closing(sqlite3.connect(str(out_path))) as dst_conn:
            src_conn.backup(dst_conn)
        try:
            os.chmod(out_path, 0o600)
        except OSError:
            pass
        created.append(str(out_path))
        backups = sorted(target_dir.glob(f"{label}_*.db"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in backups[keep:]:
            try:
                old.unlink()
            except OSError:
                pass
    log_json("info", "db_backup_complete", files=created)
    return created


def restore_db(backup_file, target_db):
    src = Path(backup_file)
    dst = Path(target_db)
    if not src.is_file():
        raise FileNotFoundError(f"Backup not found: {src}")
    with contextlib.closing(sqlite3.connect(str(src))) as src_conn, contextlib.closing(sqlite3.connect(str(dst))) as dst_conn:
        src_conn.backup(dst_conn)
    return True


def _backup_daemon():
    while True:
        time.sleep(24 * 3600)
        try:
            prune_stale_state()
            backup_dbs()
        except Exception as exc:
            log_json("error", "db_backup_failed", error=str(exc))


init_chat_db()
init_swarm_db()
prune_stale_state()


# ---------- Persistent Jobs & Session Locks (SQLite) ----------
def create_job(kind, owner_id, stage="Queued...", percent=5, meta=None):
    job_id = uuid.uuid4().hex[:12]
    now = time.time()
    with CHAT_LOCK, db_conn(CHAT_DB) as conn:
        conn.execute(
            """INSERT INTO jobs (id, kind, owner_id, ok, done, percent, stage, url, output, meta_json, started_at, updated_at, expires_at)
               VALUES (?, ?, ?, 0, 0, ?, ?, '', '', ?, ?, ?, ?)""",
            (job_id, kind, owner_id, int(percent), stage, json.dumps(meta or {}), now, now, now + JOB_TTL),
        )
    return job_id


def update_job(job_id, **fields):
    allowed = {"ok", "done", "percent", "stage", "url", "output"}
    updates = {k: (int(v) if k in ("ok", "done", "percent") else str(v)) for k, v in fields.items() if k in allowed}
    if not updates:
        return
    now = time.time()
    updates["updated_at"] = now
    cols = ", ".join(f"{k}=?" for k in updates)
    vals = list(updates.values()) + [job_id]
    with CHAT_LOCK, db_conn(CHAT_DB) as conn:
        conn.execute(f"UPDATE jobs SET {cols} WHERE id=?", vals)


def get_job(job_id, kind=None):
    with CHAT_LOCK, db_conn(CHAT_DB) as conn:
        if kind:
            row = conn.execute("SELECT * FROM jobs WHERE id=? AND kind=?", (job_id, kind)).fetchone()
        else:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["ok"] = bool(d["ok"])
    d["done"] = bool(d["done"])
    d["elapsed"] = round(time.time() - d["started_at"], 1)
    try:
        d["meta"] = json.loads(d.pop("meta_json") or "{}")
    except Exception:
        d["meta"] = {}
    return d


def safe_profile(name):
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", (name or "default").strip()).lstrip("-")
    return cleaned[:48] or "default"


def safe_session(name):
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", (name or "").strip()).lstrip("-")
    return cleaned[:48]


def _session_key(profile, session=""):
    return f"{safe_profile(profile)}::{safe_session(session) or '__default__'}"


def get_session_lock_info(profile, session=""):
    key = _session_key(profile, session)
    now = time.time()
    with CHAT_LOCK, db_conn(CHAT_DB) as conn:
        row = conn.execute("SELECT owner, busy, expires_at FROM session_locks WHERE lock_key=?", (key,)).fetchone()
        if not row:
            return {"locked": False, "owner": "", "busy": False, "expires_in": 0}
        if not row["busy"] and row["expires_at"] < now:
            conn.execute("DELETE FROM session_locks WHERE lock_key=?", (key,))
            return {"locked": False, "owner": "", "busy": False, "expires_in": 0}
        return {
            "locked": True,
            "owner": row["owner"],
            "busy": bool(row["busy"]),
            "expires_in": max(0, int(row["expires_at"] - now)),
        }


def acquire_session_lock(profile, session, owner_id):
    key = _session_key(profile, session)
    oid = (owner_id or "").strip() or "unknown"
    now = time.time()
    with CHAT_LOCK, db_conn(CHAT_DB) as conn:
        row = conn.execute("SELECT owner, busy, expires_at FROM session_locks WHERE lock_key=?", (key,)).fetchone()
        if row and (row["busy"] or row["expires_at"] >= now):
            if row["owner"] != oid:
                return False, f"Session ({key}) is currently locked by another user."
            if row["busy"]:
                return False, "A command is already running in your session. Please wait."
            conn.execute("UPDATE session_locks SET busy=1, expires_at=? WHERE lock_key=?", (now + SESSION_LEASE_TTL, key))
            return True, ""
        conn.execute(
            "INSERT OR REPLACE INTO session_locks (lock_key, owner, busy, expires_at) VALUES (?, ?, 1, ?)",
            (key, oid, now + SESSION_LEASE_TTL),
        )
        return True, ""


def finish_session_op(profile, session, owner_id):
    key = _session_key(profile, session)
    oid = (owner_id or "").strip()
    now = time.time()
    with CHAT_LOCK, db_conn(CHAT_DB) as conn:
        conn.execute(
            "UPDATE session_locks SET busy=0, expires_at=? WHERE lock_key=? AND owner=?",
            (now + SESSION_LEASE_TTL, key, oid),
        )


def release_session_lock(profile, session, owner_id, is_admin=False):
    key = _session_key(profile, session)
    oid = (owner_id or "").strip()
    with CHAT_LOCK, db_conn(CHAT_DB) as conn:
        row = conn.execute("SELECT owner, busy FROM session_locks WHERE lock_key=?", (key,)).fetchone()
        if not row:
            return True, "Session is already unlocked"
        if row["busy"] and not is_admin:
            return False, "Cannot release while a command is actively running"
        if row["owner"] != oid and not is_admin:
            return False, "Only the current session owner can release this lock"
        conn.execute("DELETE FROM session_locks WHERE lock_key=?", (key,))
        return True, "Session lock released"


# ---------- Profiles & Keyring ----------
def profile_dir(profile):
    p = safe_profile(profile)
    d = PROFILES_DIR / p
    d.mkdir(parents=True, exist_ok=True)
    return d


def profile_env_and_args(profile):
    env = os.environ.copy()
    env["PYTHON_KEYRING_BACKEND"] = "keyrings.alt.file.PlaintextKeyring"
    env["PYTHONUNBUFFERED"] = "1"
    extra_args = []
    if profile != "default":
        pdir = profile_dir(profile)
        data_dir = pdir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        env["XDG_DATA_HOME"] = str(data_dir)
        env["APPDATA"] = str(data_dir)
        env["LOCALAPPDATA"] = str(data_dir)
        extra_args = ["--config", str(pdir / "colab-config.json")]
    return env, extra_args


def _profile_keyring_cfg_paths(profile):
    p = safe_profile(profile)
    if p == "default":
        return [
            Path.home() / ".local" / "share" / "python_keyring" / "keyring_pass.cfg",
            Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Python Keyring" / "keyring_pass.cfg",
            Path(os.environ.get("APPDATA", Path.home())) / "Python Keyring" / "keyring_pass.cfg",
        ]
    data_dir = profile_dir(p) / "data"
    return [
        data_dir / "python_keyring" / "keyring_pass.cfg",
        data_dir / "Python Keyring" / "keyring_pass.cfg",
    ]


def get_profile_key(profile):
    p = safe_profile(profile)
    saved_file = profile_dir(p) / "saved_key.txt"
    if saved_file.is_file():
        val = decrypt_secret(saved_file.read_text(encoding="utf-8").strip())
        if val:
            return val
    for cfg_path in _profile_keyring_cfg_paths(p):
        if cfg_path.is_file():
            cp = configparser.ConfigParser()
            try:
                cp.read(cfg_path, encoding="utf-8")
                if cp.has_option(KEYRING_SERVICE, KEYRING_USER):
                    raw = cp.get(KEYRING_SERVICE, KEYRING_USER).strip()
                    try:
                        return base64.b64decode(raw.encode("ascii")).decode("utf-8")
                    except Exception:
                        return raw
            except Exception:
                pass
    return ""


def has_profile_key(profile):
    return bool(get_profile_key(profile))


def save_profile_key(profile, key_value):
    p = safe_profile(profile)
    key_value = (key_value or "").strip()
    if not key_value:
        return False, "Empty key/token"
    pdir = profile_dir(p)
    saved_file = pdir / "saved_key.txt"
    saved_file.write_text(encrypt_secret(key_value), encoding="utf-8")
    try:
        os.chmod(saved_file, 0o600)
    except OSError:
        pass
    # shortcut: google-colab-cli expects PlaintextKeyring INI format; encrypted copy lives in saved_key.txt
    encoded = base64.b64encode(key_value.encode("utf-8")).decode("ascii")
    for cfg_path in _profile_keyring_cfg_paths(p):
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cp = configparser.ConfigParser()
        if cfg_path.is_file():
            try:
                cp.read(cfg_path, encoding="utf-8")
            except Exception:
                pass
        if not cp.has_section(KEYRING_SERVICE):
            cp.add_section(KEYRING_SERVICE)
        cp.set(KEYRING_SERVICE, KEYRING_USER, encoded)
        with open(cfg_path, "w", encoding="utf-8") as f:
            cp.write(f)
        try:
            os.chmod(cfg_path, 0o600)
        except OSError:
            pass
    return True, "Saved key to encrypted profile store"


# ---------- Safe File Storage & Google Drive ----------
def invalidate_outputs_cache():
    with OUTPUTS_CACHE_LOCK:
        OUTPUTS_CACHE["ts"] = 0.0


def list_outputs_cached():
    now = time.time()
    with OUTPUTS_CACHE_LOCK:
        if now - OUTPUTS_CACHE["ts"] < OUTPUTS_CACHE_TTL and OUTPUTS_CACHE["files"]:
            return OUTPUTS_CACHE["files"]
    files = []
    if OUTPUTS_DIR.exists():
        entries = []
        for f in OUTPUTS_DIR.iterdir():
            if f.is_file():
                try:
                    st = f.stat()
                    entries.append((st.st_mtime, {"name": f.name, "size": st.st_size, "url": f"/outputs/{f.name}", "mtime": st.st_mtime}))
                except OSError:
                    pass
        entries.sort(key=lambda x: x[0], reverse=True)
        files = [item for _, item in entries]
    with OUTPUTS_CACHE_LOCK:
        OUTPUTS_CACHE["ts"] = now
        OUTPUTS_CACHE["files"] = files
    return files


def save_file_local(filename, content, owner_id=""):
    raw_name = os.path.basename((filename or "").strip())[:120]
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", raw_name) if raw_name else f"note_{uuid.uuid4().hex[:6]}.md"
    if not safe_name or safe_name in (".", "..") or safe_name.startswith("."):
        safe_name = f"note_{uuid.uuid4().hex[:6]}.md"
    dest = OUTPUTS_DIR / safe_name
    if dest.exists():
        stem = dest.stem[:80]
        suffix = dest.suffix[:16]
        safe_name = f"{stem}_{uuid.uuid4().hex[:6]}{suffix}"
        dest = OUTPUTS_DIR / safe_name
    if dest.resolve().parent != OUTPUTS_DIR.resolve():
        raise ValueError("Invalid output path")
    dest.write_text(str(content), encoding="utf-8")
    record_output_owner(safe_name, owner_id)
    invalidate_outputs_cache()
    return safe_name, dest


def record_output_owner(filename, owner_id=""):
    if not filename:
        return
    with CHAT_LOCK, db_conn(CHAT_DB) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO output_files (filename, owner_id, created_at) VALUES (?, ?, ?)",
            (filename, owner_id or "", time.time()),
        )


def get_output_owners_map():
    with CHAT_LOCK, db_conn(CHAT_DB) as conn:
        return {r["filename"]: r["owner_id"] for r in conn.execute("SELECT filename, owner_id FROM output_files").fetchall()}


def register_profile_meta(name, owner_id, shared_pool=False):
    p = safe_profile(name)
    with CHAT_LOCK, db_conn(CHAT_DB) as conn:
        existing = conn.execute("SELECT name, owner_id FROM colab_profiles WHERE name=?", (p,)).fetchone()
        if existing:
            return existing["owner_id"]
        conn.execute(
            "INSERT INTO colab_profiles (name, owner_id, shared_pool, enabled, created_at) VALUES (?, ?, ?, 1, ?)",
            (p, owner_id or "", 1 if shared_pool else 0, time.time()),
        )
    return owner_id or ""


def get_profile_meta(name):
    p = safe_profile(name)
    with CHAT_LOCK, db_conn(CHAT_DB) as conn:
        row = conn.execute(
            """SELECT c.name, c.owner_id, c.shared_pool, c.enabled, c.created_at, COALESCE(u.username, '') AS owner_name
               FROM colab_profiles c LEFT JOIN users u ON c.owner_id = u.id WHERE c.name=?""",
            (p,),
        ).fetchone()
    return dict(row) if row else None


def can_user_use_profile(user, profile_name):
    p = safe_profile(profile_name)
    meta = get_profile_meta(p)
    if not meta:
        return user["role"] == "admin"
    if not meta["enabled"] and user["role"] != "admin":
        return False
    if meta["owner_id"] == user["id"]:
        return True
    # Admin may route jobs ONLY to profiles whose owner explicitly opted into shared_pool
    if user["role"] == "admin" and (meta["owner_id"] == "" or meta["shared_pool"]):
        return True
    return False


def list_accessible_profiles(user):
    disk_names = set(list_profiles())
    with CHAT_LOCK, db_conn(CHAT_DB) as conn:
        # Ensure disk profiles have metadata rows (default/legacy owned by '')
        for nm in disk_names:
            conn.execute(
                "INSERT OR IGNORE INTO colab_profiles (name, owner_id, shared_pool, enabled, created_at) VALUES (?, '', 0, 1, ?)",
                (nm, time.time()),
            )
        rows = [
            dict(r)
            for r in conn.execute(
                """SELECT c.name, c.owner_id, c.shared_pool, c.enabled, c.created_at, COALESCE(u.username, 'system') AS owner_name
                   FROM colab_profiles c LEFT JOIN users u ON c.owner_id = u.id ORDER BY c.created_at ASC, c.name ASC"""
            ).fetchall()
        ]
    out = []
    for r in rows:
        if r["name"] not in disk_names:
            continue
        is_owner = r["owner_id"] == user["id"]
        is_admin_usable = user["role"] == "admin" and (r["owner_id"] == "" or bool(r["shared_pool"]))
        if is_owner or is_admin_usable:
            r["is_owner"] = is_owner
            r["shared_pool"] = bool(r["shared_pool"])
            r["enabled"] = bool(r["enabled"])
            out.append(r)
        elif user["role"] == "admin":
            # Admin sees existence/consent state only, NOT usability when owner kept it private
            r["is_owner"] = False
            r["shared_pool"] = False
            r["enabled"] = bool(r["enabled"])
            r["private_to_owner"] = True
            out.append(r)
    return out


def pick_pool_profile(user):
    """Select an unlocked enabled profile usable by this user (least recently updated first)."""
    cands = [p for p in list_accessible_profiles(user) if p.get("enabled") and not p.get("private_to_owner")]
    unlocked = [p for p in cands if not get_session_lock_info(p["name"], "").get("locked")]
    return unlocked[0]["name"] if unlocked else (cands[0]["name"] if cands else "")


def _extract_drive_folder_id(val):
    s = (val or "").strip()
    m = re.search(r"/folders/([a-zA-Z0-9_-]+)", s)
    if m:
        return m.group(1)
    return re.sub(r"[^a-zA-Z0-9_-]", "", s)


def get_drive_config():
    cfg = PROFILES_DIR / "drive_config.json"
    if cfg.is_file():
        try:
            return json.loads(cfg.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"folder_id": "", "folder_url": "", "owner_profile": "default"}


def save_drive_config(folder_input, owner_profile="default"):
    fid = _extract_drive_folder_id(folder_input)
    data = {
        "folder_id": fid,
        "folder_url": f"https://drive.google.com/drive/folders/{fid}" if fid else "",
        "owner_profile": safe_profile(owner_profile or "default"),
    }
    (PROFILES_DIR / "drive_config.json").write_text(json.dumps(data), encoding="utf-8")
    return data


def _read_keyring_token(profile):
    val = get_profile_key(profile)
    if val:
        return val
    env, _ = profile_env_and_args(safe_profile(profile))
    try:
        proc = subprocess.run(
            [sys.executable, "-c", f"import keyring; print(keyring.get_password({KEYRING_SERVICE!r}, {KEYRING_USER!r}) or '')"],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return (proc.stdout or "").strip()
    except Exception:
        return ""


def get_drive_access_token(profile="default"):
    source_profile = safe_profile(profile)
    raw = _read_keyring_token(source_profile)
    if not raw:
        return None, "No authenticated Google account found for this profile. Sign in via Google Account first."
    try:
        info = json.loads(raw)
        from google.oauth2.credentials import Credentials
        from google.auth.transport.requests import Request
        creds = Credentials.from_authorized_user_info(info)
        if not creds.valid and creds.refresh_token:
            creds.refresh(Request())
            # Save refreshed token strictly back to the exact source profile
            save_profile_key(source_profile, creds.to_json())
        return creds.token, ""
    except Exception as exc:
        log_json("warning", "drive_auth_error", error=str(exc))
        return None, "Drive authentication failed. Re-sign in via Google Accounts."


def upload_to_google_drive(filename, content, profile="default", folder_id=""):
    token, err = get_drive_access_token(profile)
    if not token:
        return {"ok": False, "output": err}
    meta = {"name": filename}
    if folder_id:
        meta["parents"] = [folder_id]
    boundary = "gpuuuBoundary" + secrets.token_hex(16)
    ctype = mimetypes.guess_type(filename)[0] or "text/plain"
    body = (
        f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n"
        f"{json.dumps(meta)}\r\n"
        f"--{boundary}\r\nContent-Type: {ctype}; charset=UTF-8\r\n\r\n"
        f"{content}\r\n--{boundary}--\r\n"
    ).encode("utf-8")

    def _do_upload():
        req = urllib.request.Request(
            "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id,name,webViewLink",
            data=body,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": f"multipart/related; boundary={boundary}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        d = retry_call(_do_upload, attempts=2, base_delay=0.5, retry_on=(OSError, TimeoutError))
        fid = d.get("id", "")
        view_url = d.get("webViewLink") or (f"https://drive.google.com/file/d/{fid}/view" if fid else "")
        return {"ok": True, "file_id": fid, "drive_url": view_url, "name": d.get("name", filename)}
    except urllib.error.HTTPError as e:
        log_json("warning", "drive_upload_http_error", status=e.code)
        return {"ok": False, "output": f"Drive upload failed (HTTP {e.code})"}
    except Exception as exc:
        log_json("warning", "drive_upload_error", error=str(exc))
        return {"ok": False, "output": "Drive upload failed"}


# ---------- SSRF-Safe Web Fetch & Search ----------
NAT64_NET = ipaddress.ip_network("64:ff9b::/96")
TEREDO_NET = ipaddress.ip_network("2001::/32")
SIXTOFOUR_NET = ipaddress.ip_network("2002::/16")
ALLOWED_FETCH_PORTS = {80, 443}


def _is_blocked_ip(ip_str):
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        elif ip in NAT64_NET or ip in TEREDO_NET or ip in SIXTOFOUR_NET:
            return True
    return (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or (isinstance(ip, ipaddress.IPv4Address) and ip in CGNAT_NET)
    )


def _resolve_public_ip(hostname, port):
    if not hostname:
        raise ValueError("Missing host")
    infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    if not infos:
        raise ValueError("DNS resolution failed")
    validated = []
    for family, _, _, _, sockaddr in infos:
        ip_str = sockaddr[0]
        if _is_blocked_ip(ip_str):
            raise ValueError("Blocked private or reserved destination IP")
        validated.append((family, ip_str))
    return validated[0]


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host, port, pinned_ip, timeout=5, context=None):
        super().__init__(host, port=port, timeout=timeout, context=context or ssl.create_default_context())
        self._pinned_ip = pinned_ip

    def connect(self):
        sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


def _safe_http_get(url, headers=None, timeout=5, max_bytes=150000, max_redirects=3):
    cur_url = url
    req_headers = dict(headers or {})
    for _ in range(max_redirects + 1):
        parsed = urllib.parse.urlparse(cur_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("Only http and https URLs are allowed")
        if parsed.username or parsed.password:
            raise ValueError("Credentials in URLs are not allowed")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if port not in ALLOWED_FETCH_PORTS:
            raise ValueError("Only standard HTTP/HTTPS ports are allowed")
        _, pinned_ip = _resolve_public_ip(parsed.hostname, port)
        path = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
        if parsed.scheme == "https":
            conn = _PinnedHTTPSConnection(parsed.hostname, port, pinned_ip, timeout=timeout)
        else:
            conn = http.client.HTTPConnection(pinned_ip, port=port, timeout=timeout)
        try:
            hdrs = {**req_headers, "Host": parsed.hostname}
            conn.request("GET", path, headers=hdrs)
            resp = conn.getresponse()
            if resp.status in (301, 302, 303, 307, 308):
                loc = resp.getheader("Location")
                if not loc:
                    raise ValueError("Redirect missing Location")
                cur_url = urllib.parse.urljoin(cur_url, loc)
                continue
            if resp.status >= 400:
                raise urllib.error.HTTPError(cur_url, resp.status, resp.reason, resp.headers, None)
            return resp.read(max_bytes)
        finally:
            conn.close()
    raise ValueError("Too many redirects")


def _strip_html(raw_html):
    txt = re.sub(r"<(script|style)[^>]*>[\s\S]*?</\1>", " ", raw_html, flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def _safe_public_url(url):
    try:
        p = urllib.parse.urlparse(url)
        return url if p.scheme in ("http", "https") and p.hostname else ""
    except Exception:
        return ""


def fetch_web_context(query_text):
    urls = re.findall(r"https?://\S+", query_text or "")
    sources = []
    snippets = []
    headers = {"User-Agent": "Mozilla/5.0 (compatible; gpuuu/1.0)"}
    for u in urls[:2]:
        try:
            raw = retry_call(lambda target=u: _safe_http_get(target, headers=headers, timeout=5, max_bytes=150000), attempts=2, base_delay=0.3, retry_on=(OSError, TimeoutError))
            body = _strip_html(raw.decode("utf-8", errors="replace"))[:3500]
            sources.append({"title": u, "url": u})
            snippets.append(f"URL: {u}\nContent: {body}")
        except Exception:
            snippets.append(f"URL: {u}\nError: Could not fetch URL safely")
    if not urls and query_text:
        try:
            q = urllib.parse.urlencode({"q": query_text[:200]})
            search_url = f"https://html.duckduckgo.com/html/?{q}"
            raw = retry_call(lambda: _safe_http_get(search_url, headers=headers, timeout=5, max_bytes=200000), attempts=2, base_delay=0.3, retry_on=(OSError, TimeoutError))
            html_doc = raw.decode("utf-8", errors="replace")
            links = re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)</a>', html_doc)
            snips = re.findall(r'class="result__snippet"[^>]*>([\s\S]*?)</a>', html_doc)
            for idx, (href, title_raw) in enumerate(links[:5]):
                title = _strip_html(title_raw)
                snip = _strip_html(snips[idx]) if idx < len(snips) else ""
                real_url = urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get("uddg", [href])[0]
                clean_url = _safe_public_url(real_url)
                if not clean_url:
                    continue
                sources.append({"title": title or clean_url, "url": clean_url})
                snippets.append(f"[{idx+1}] {title} ({clean_url})\n{snip}")
        except Exception:
            snippets.append("Web search temporarily unavailable")
    return "\n\n".join(snippets), sources


# ---------- Optional External OpenAI-Compatible Backend ----------
def call_external_llm(model, messages, max_tokens=20000):
    if not EXTERNAL_LLM_BASE_URL:
        return None
    if not LLM_BREAKER.allow():
        return {"ok": False, "output": "External LLM backend circuit breaker open; retrying shortly."}
    url = f"{EXTERNAL_LLM_BASE_URL}/chat/completions"
    payload = json.dumps({"model": model, "messages": messages, "max_tokens": max_tokens}).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if EXTERNAL_LLM_API_KEY:
        headers["Authorization"] = f"Bearer {EXTERNAL_LLM_API_KEY}"

    def _call():
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read(2 * 1024 * 1024).decode("utf-8"))

    try:
        data = retry_call(_call, attempts=2, base_delay=0.5, retry_on=(OSError, TimeoutError))
        LLM_BREAKER.record_success()
        choice = (data.get("choices") or [{}])[0]
        reply = (choice.get("message") or {}).get("content", "")
        return {"ok": True, "reply": reply, "backend": "external"}
    except Exception as exc:
        LLM_BREAKER.record_failure()
        log_json("warning", "external_llm_error", error=str(exc))
        return {"ok": False, "output": "External LLM backend failed"}


# ---------- Colab CLI Helpers ----------
def parse_account_specs(usage_res, sessions_res, profile="default"):
    usage_out = (usage_res or {}).get("output", "")
    sess_out = (sessions_res or {}).get("output", "")
    has_key = has_profile_key(profile)
    auth_err = any(
        kw in (usage_out + " " + sess_out).lower()
        for kw in ("not logged in", "authenticate", "oauth", "no credentials", "not recognized", "command timed out")
    )
    authenticated = bool((usage_res or {}).get("ok") or (sessions_res or {}).get("ok")) and not auth_err

    balance = "—"
    m_bal = re.search(r"Current balance:\s*([^\r\n]+)", usage_out, re.IGNORECASE)
    if m_bal:
        balance = m_bal.group(1).strip()
    else:
        m_cu = re.search(r"(\d+(?:\.\d+)?)\s*(?:compute\s*units?|CU)\b", usage_out, re.IGNORECASE)
        if m_cu:
            balance = f"{m_cu.group(1)} CU"
        elif authenticated:
            balance = "Free Tier"

    burn_rate = "—"
    m_rate = re.search(r"(?:Consumption|Burn|Usage)\s*rate:\s*([^\r\n]+)", usage_out, re.IGNORECASE)
    if m_rate:
        burn_rate = m_rate.group(1).strip()
    else:
        m_hr = re.search(r"(\d+(?:\.\d+)?\s*(?:CU|units?)\s*/\s*h(?:r|our)?)", usage_out, re.IGNORECASE)
        if m_hr:
            burn_rate = m_hr.group(1).strip()

    tier = "Free"
    low_u = usage_out.lower()
    if "pro+" in low_u:
        tier = "Colab Pro+"
    elif "pro" in low_u:
        tier = "Colab Pro"
    elif "pay as you go" in low_u or "payg" in low_u:
        tier = "Pay-As-You-Go"

    active_sessions = 0
    gpu = "None"
    if sess_out and "no active sessions" not in sess_out.lower() and (sessions_res or {}).get("ok"):
        lines = [ln.strip() for ln in sess_out.splitlines() if ln.strip() and not ln.strip().startswith("-")]
        active_sessions = max(1, len(lines))
        for g in ("A100", "V100", "L4", "T4", "TPU", "CPU"):
            if re.search(rf"\b{g}\b", sess_out, re.IGNORECASE):
                gpu = g
                break
        if gpu == "None":
            gpu = "Active"

    specs = {
        "authenticated": authenticated,
        "has_key": has_key,
        "balance": balance,
        "burn_rate": burn_rate,
        "tier": tier,
        "active_sessions": active_sessions,
        "gpu": gpu,
        "updated_at": time.time(),
    }
    with SPECS_CACHE_LOCK:
        SPECS_CACHE[profile] = specs
    try:
        (profile_dir(profile) / "specs.json").write_text(json.dumps(specs), encoding="utf-8")
    except Exception:
        pass
    return specs


def load_cached_specs(profile):
    with SPECS_CACHE_LOCK:
        if profile in SPECS_CACHE:
            return SPECS_CACHE[profile]
    sf = profile_dir(profile) / "specs.json"
    if sf.is_file():
        try:
            data = json.loads(sf.read_text(encoding="utf-8"))
            with SPECS_CACHE_LOCK:
                SPECS_CACHE[profile] = data
            return data
        except Exception:
            pass
    return {
        "authenticated": False,
        "has_key": has_profile_key(profile),
        "balance": "Not fetched",
        "burn_rate": "—",
        "tier": "—",
        "active_sessions": 0,
        "gpu": "None",
        "updated_at": 0,
    }


def _colab_bin():
    for candidate in (
        BASE_DIR / ".venv" / "Scripts" / "colab.exe",
        BASE_DIR / ".venv" / "bin" / "colab",
    ):
        if candidate.is_file():
            return str(candidate)
    return "colab"


def run_colab(args, profile="default", timeout=60):
    env, extra = profile_env_and_args(safe_profile(profile))
    try:
        proc = subprocess.run(
            [_colab_bin(), *extra, *args],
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
        s = safe_session(session)
        if s:
            args += ["-s", s]
        return run_colab(args, profile=profile, timeout=timeout + 15)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def ensure_t4_session(profile="default", session=""):
    sess_check = run_colab(["sessions"], profile=profile, timeout=20)
    out = sess_check.get("output", "")
    if "No active sessions" in out or not sess_check.get("ok"):
        args = ["new", "--gpu", "T4"]
        s = safe_session(session)
        if s:
            args += ["-s", s]
        res = run_colab(args, profile=profile, timeout=90)
        if not res.get("ok") and ("Allocation refused" in res.get("output", "") or "too many" in res.get("output", "").lower()):
            # Never auto-kill active sessions; let the operator decide or switch profiles
            return {
                "ok": False,
                "code": 503,
                "output": "Colab T4 allocation refused (quota or active session limit). Stop an unused session manually, switch account, or retry shortly.",
            }
        return res
    return {"ok": True, "output": out}


def list_profiles():
    names = ["default"]
    if PROFILES_DIR.exists():
        for p in sorted(PROFILES_DIR.iterdir()):
            if p.is_dir() and p.name != "default":
                names.append(p.name)
    return names


def _build_image_code(img_model, prompt, img_w, img_h, remote_file):
    cb_helper = """
def make_cb(total):
    def _cb(pipe, step, ts, kwargs):
        pct = 30 + int(((step + 1) / max(1, total)) * 60)
        print(f"STAGE:{pct}:Generating step {step+1}/{total}...", flush=True)
        return kwargs
    return _cb
"""
    if img_model in ("juggernaut-xl", "realvis-xl", "pony-v6-xl", "animagine-xl"):
        repo_map = {
            "juggernaut-xl": ("RunDiffusion/Juggernaut-XL-v9", "Juggernaut-XL-v9", ""),
            "realvis-xl": ("SG161222/RealVisXL_V4.0", "RealVisXL-V4.0", ""),
            "pony-v6-xl": ("LyliaEngine/Pony_Diffusion_V6_XL", "Pony-Diffusion-V6-XL", "score_9, score_8_up, score_7_up, "),
            "animagine-xl": ("cagliostrolab/animagine-xl-3.1", "Animagine-XL-3.1", "masterpiece, best quality, very aesthetic, "),
        }
        repo_id, model_label, prefix = repo_map[img_model]
        full_prompt = prefix + prompt
        if img_model == "pony-v6-xl":
            neg = "score_1, score_2, score_3, blurry, deformed, low quality"
        elif img_model == "animagine-xl":
            neg = "lowres, bad anatomy, bad hands, worst quality, low quality, jpeg artifacts, blurry"
        else:
            neg = "flat, plastic skin, cartoon, blurry, low contrast, bad anatomy, deformed"
        steps = 28
        code = f"""
import gc, shutil, subprocess, sys
print("STAGE:18:Checking Python packages & clearing VRAM...", flush=True)
import os
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
if shutil.which("ollama"):
    subprocess.run("ollama ps --format '{{{{.Name}}}}' 2>/dev/null | xargs -r -n1 ollama stop || true", shell=True)
try:
    import diffusers, accelerate
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "diffusers", "transformers", "accelerate", "safetensors"])
import torch
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
{cb_helper}
gc.collect(); torch.cuda.empty_cache()
print("STAGE:25:Loading {model_label} weights...", flush=True)
try:
    pipe = StableDiffusionXLPipeline.from_pretrained({repo_id!r}, torch_dtype=torch.float16, variant="fp16", use_safetensors=True, low_cpu_mem_usage=True)
except ValueError:
    pipe = StableDiffusionXLPipeline.from_pretrained({repo_id!r}, torch_dtype=torch.float16, use_safetensors=True, low_cpu_mem_usage=True)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
pipe.enable_attention_slicing()
if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"): pipe.vae.enable_tiling()
if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"): pipe.vae.enable_slicing()
pipe.enable_model_cpu_offload()
print("STAGE:30:Starting {steps} denoising steps...", flush=True)
img = pipe({full_prompt!r}, negative_prompt={neg!r}, num_inference_steps={steps}, guidance_scale=7.0, width={img_w}, height={img_h}, callback_on_step_end=make_cb({steps})).images[0]
img.save({remote_file!r})
del pipe
gc.collect(); torch.cuda.empty_cache()
print("MEDIA_READY", flush=True)
"""
        return model_label, code

    if img_model == "flux-schnell":
        steps = 4
        code = f"""
import gc, shutil, subprocess, sys
print("STAGE:18:Checking Python packages & clearing VRAM...", flush=True)
import os
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
if shutil.which("ollama"):
    subprocess.run("ollama ps --format '{{{{.Name}}}}' 2>/dev/null | xargs -r -n1 ollama stop || true", shell=True)
try:
    import diffusers, accelerate, sentencepiece, protobuf
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "diffusers", "transformers", "accelerate", "safetensors", "sentencepiece", "protobuf"])
import torch
from diffusers import FluxPipeline
{cb_helper}
gc.collect(); torch.cuda.empty_cache()
print("STAGE:25:Loading FLUX.1-schnell (12B ungated)...", flush=True)
pipe = FluxPipeline.from_pretrained("unsloth/FLUX.1-schnell", torch_dtype=torch.float16, low_cpu_mem_usage=True)
if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"): pipe.vae.enable_tiling()
if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"): pipe.vae.enable_slicing()
pipe.enable_sequential_cpu_offload()
print("STAGE:30:Generating 4 steps...", flush=True)
img = pipe({prompt!r}, num_inference_steps={steps}, guidance_scale=0.0, max_sequence_length=256, width={img_w}, height={img_h}, callback_on_step_end=make_cb({steps})).images[0]
img.save({remote_file!r})
del pipe
gc.collect(); torch.cuda.empty_cache()
print("MEDIA_READY", flush=True)
"""
        return "FLUX.1-schnell", code

    steps = 4
    code = f"""
import gc, shutil, subprocess, sys
if shutil.which("ollama"):
    subprocess.run("ollama ps --format '{{{{.Name}}}}' 2>/dev/null | xargs -r -n1 ollama stop || true", shell=True)
try:
    import diffusers, accelerate
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "diffusers", "transformers", "accelerate", "safetensors"])
import torch
from diffusers import StableDiffusionXLPipeline, EulerDiscreteScheduler
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
{cb_helper}
gc.collect(); torch.cuda.empty_cache()
print("STAGE:25:Loading SDXL-Lightning...", flush=True)
base = "stabilityai/stable-diffusion-xl-base-1.0"
repo = "ByteDance/SDXL-Lightning"
ckpt = "sdxl_lightning_4step_unet.safetensors"
pipe = StableDiffusionXLPipeline.from_pretrained(base, torch_dtype=torch.float16, variant="fp16", low_cpu_mem_usage=True)
pipe.unet.load_state_dict(load_file(hf_hub_download(repo, ckpt), device="cpu"))
pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
pipe.enable_attention_slicing()
if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"): pipe.vae.enable_tiling()
if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"): pipe.vae.enable_slicing()
pipe.enable_model_cpu_offload()
print("STAGE:30:Generating 4 steps...", flush=True)
img = pipe({prompt!r}, num_inference_steps={steps}, guidance_scale=0, width={img_w}, height={img_h}, callback_on_step_end=make_cb({steps})).images[0]
img.save({remote_file!r})
del pipe
gc.collect(); torch.cuda.empty_cache()
print("MEDIA_READY", flush=True)
"""
    return "SDXL-Lightning", code


def _run_streaming_colab_job(job_id, code, profile, session, timeout=420):
    env, extra = profile_env_and_args(safe_profile(profile))
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_path = tmp.name
    lines = []
    try:
        args = [_colab_bin(), *extra, "exec", "-f", tmp_path, "--timeout", str(timeout)]
        s = safe_session(session)
        if s:
            args += ["-s", s]
        proc = subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for raw_line in proc.stdout:
            ln = re.sub(r"\x1b\[[0-9;]*m", "", raw_line.rstrip("\r\n"))
            if ln.startswith("STAGE:"):
                parts = ln.split(":", 2)
                if len(parts) == 3 and parts[1].isdigit():
                    update_job(job_id, percent=int(parts[1]), stage=parts[2])
                    continue
            lines.append(ln)
        proc.wait(timeout=30)
        return proc.returncode == 0, "\n".join(lines).strip()
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ---------- Auth & RBAC Helpers ----------
def _read_static_cached(filename, cache):
    fpath = BASE_DIR / filename
    st = fpath.stat()
    with CACHE_LOCK:
        if cache["mtime_ns"] != st.st_mtime_ns or not cache["data"]:
            cache["data"] = fpath.read_bytes()
            cache["mtime_ns"] = st.st_mtime_ns
        return cache["data"]


def _user_count():
    with CHAT_LOCK, db_conn(CHAT_DB) as conn:
        return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]


def _create_auth_session(user_id):
    raw_token = secrets.token_urlsafe(32)
    csrf_token = secrets.token_urlsafe(24)
    now = time.time()
    with CHAT_LOCK, db_conn(CHAT_DB) as conn:
        conn.execute(
            "INSERT INTO auth_sessions (token_hash, user_id, csrf_token, created_at, last_seen, expires_at) VALUES (?, ?, ?, ?, ?, ?)",
            (hash_token(raw_token), user_id, csrf_token, now, now, now + AUTH_SESSION_ABS_TTL),
        )
    return raw_token, csrf_token


def _delete_auth_session(raw_token):
    if not raw_token:
        return
    with CHAT_LOCK, db_conn(CHAT_DB) as conn:
        conn.execute("DELETE FROM auth_sessions WHERE token_hash=?", (hash_token(raw_token),))


def _clamp_int(val, default, lo, hi):
    try:
        n = int(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, n))


def _is_loopback(ip_str):
    try:
        return ipaddress.ip_address(ip_str).is_loopback
    except ValueError:
        return False


def _role_allowed(role, allowed_roles):
    return role in allowed_roles


# ---------- HTTP Handler ----------
class ColabChatHandler(http.server.BaseHTTPRequestHandler):
    timeout = 15

    def _client_ip(self):
        return self.client_address[0] if self.client_address else "unknown"

    def _get_cookie_token(self):
        raw = self.headers.get("Cookie", "")
        if not raw:
            return ""
        jar = http.cookies.SimpleCookie()
        try:
            jar.load(raw)
        except http.cookies.CookieError:
            return ""
        morsel = jar.get(COOKIE_NAME)
        return morsel.value if morsel else ""

    def _get_session_user(self):
        raw_token = self._get_cookie_token()
        if not raw_token:
            return None
        now = time.time()
        th = hash_token(raw_token)
        with CHAT_LOCK, db_conn(CHAT_DB) as conn:
            row = conn.execute(
                """SELECT u.id, u.username, u.role, s.csrf_token, s.expires_at, s.last_seen
                   FROM auth_sessions s JOIN users u ON s.user_id = u.id
                   WHERE s.token_hash=?""",
                (th,),
            ).fetchone()
            if not row:
                return None
            if row["expires_at"] < now or row["last_seen"] < (now - AUTH_SESSION_IDLE_TTL):
                conn.execute("DELETE FROM auth_sessions WHERE token_hash=?", (th,))
                return None
            if (now - row["last_seen"]) > 60:
                conn.execute("UPDATE auth_sessions SET last_seen=? WHERE token_hash=?", (now, th))
            return {
                "id": row["id"],
                "username": row["username"],
                "role": row["role"],
                "csrf_token": row["csrf_token"],
                "token": raw_token,
            }

    def _set_common_headers(self, extra_headers=None, is_attachment=False, filename=""):
        self.send_header("X-Request-Id", getattr(self, "_req_id", ""))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        # shortcut: inline scripts/styles kept because index.html is a single-file SPA with inline handlers
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
            "style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
            "frame-src 'self' about: blob: data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        )
        if GPUUU_SECURE_COOKIES:
            self.send_header("Strict-Transport-Security", "max-age=63072000; includeSubDomains")
        if getattr(self, "_path_only", "").startswith("/api/"):
            self.send_header("Cache-Control", "no-store")
        if is_attachment:
            safe_fn = re.sub(r'[^a-zA-Z0-9._-]', "_", os.path.basename(filename or "download.bin"))
            self.send_header("Content-Disposition", f'attachment; filename="{safe_fn}"')
        if extra_headers:
            for k, v in extra_headers:
                self.send_header(k, v)

    def _send_bytes(self, status, body, content_type, compressible=True, extra_headers=None, is_attachment=False, filename=""):
        enc_gzip = False
        if compressible and len(body) >= 1024 and "gzip" in (self.headers.get("Accept-Encoding") or "").lower():
            body = gzip.compress(body, compresslevel=5)
            enc_gzip = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if compressible:
            self.send_header("Vary", "Accept-Encoding")
        if enc_gzip:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self._set_common_headers(extra_headers=extra_headers, is_attachment=is_attachment, filename=filename)
        self.end_headers()
        self.wfile.write(body)
        self._resp_status = status

    def _send_json(self, status, payload, extra_headers=None):
        self._send_bytes(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8", compressible=True, extra_headers=extra_headers)

    def _make_cookie_header(self, token, max_age=AUTH_SESSION_ABS_TTL):
        parts = [f"{COOKIE_NAME}={token}", "HttpOnly", "SameSite=Lax", "Path=/", f"Max-Age={max_age}"]
        if GPUUU_SECURE_COOKIES:
            parts.append("Secure")
        return ("Set-Cookie", "; ".join(parts))

    def _check_rate(self, bucket, limit, window_s=60):
        ok, retry = RATE_LIMITER.allow(f"{bucket}:{self._client_ip()}", limit, window_s)
        if not ok:
            log_json("warning", "rate_limited", bucket=bucket, ip=self._client_ip(), request_id=self._req_id)
            self._send_json(429, {"ok": False, "error": "Too many requests. Please slow down."}, extra_headers=[("Retry-After", str(retry))])
        return ok

    def _check_origin_csrf(self, user):
        origin = self.headers.get("Origin", "").rstrip("/")
        if origin:
            host = self.headers.get("Host", "")
            allowed = {f"http://{host}", f"https://{host}"} | GPUUU_ALLOWED_ORIGINS
            if origin not in allowed:
                log_json("warning", "csrf_origin_denied", origin=origin, request_id=self._req_id)
                self._send_json(403, {"ok": False, "error": "Cross-origin request denied"})
                return False
        hdr_csrf = self.headers.get("X-CSRF-Token", "")
        if not hdr_csrf or not hmac.compare_digest(hdr_csrf, user["csrf_token"]):
            log_json("warning", "csrf_token_denied", user_id=user["id"], request_id=self._req_id)
            self._send_json(403, {"ok": False, "error": "Missing or invalid CSRF token"})
            return False
        return True

    def _require_auth(self, roles=None, check_csrf=False):
        user = self._get_session_user()
        if not user:
            self._send_json(401, {"ok": False, "error": "Authentication required"})
            return None
        self._user_id = user["id"]
        if roles and not _role_allowed(user["role"], roles):
            log_json("warning", "authz_denied", user_id=user["id"], role=user["role"], path=self._path_only, request_id=self._req_id)
            self._send_json(403, {"ok": False, "error": "Forbidden: insufficient role"})
            return None
        if check_csrf and not self._check_origin_csrf(user):
            return None
        return user

    def _require_worker_token(self):
        if not SWARM_TOKEN:
            self._send_json(503, {"ok": False, "error": "SWARM_TOKEN is not configured on server"})
            return False
        tok = self.headers.get("X-Worker-Token", "")
        if not hmac.compare_digest(tok, SWARM_TOKEN):
            log_json("warning", "worker_auth_failed", ip=self._client_ip(), request_id=self._req_id)
            self._send_json(401, {"ok": False, "error": "Invalid worker token"})
            return False
        return True

    def _require_api_key(self):
        if not GPUUU_API_KEY:
            self._send_json(503, {"error": {"message": "GPUUU_API_KEY is not configured on server", "type": "server_error"}})
            return False
        auth_hdr = self.headers.get("Authorization", "")
        if not auth_hdr.startswith("Bearer ") or not hmac.compare_digest(auth_hdr[7:], GPUUU_API_KEY):
            log_json("warning", "api_key_failed", ip=self._client_ip(), request_id=self._req_id)
            self._send_json(401, {"error": {"message": "Invalid API key", "type": "invalid_request_error"}})
            return False
        return True

    def _begin_req(self):
        self._req_t0 = time.time()
        self._req_id = uuid.uuid4().hex[:12]
        self._resp_status = 0
        self._user_id = ""
        self._path_only = urllib.parse.urlparse(self.path).path

    def _end_req(self):
        ms = round((time.time() - self._req_t0) * 1000, 1)
        if self._path_only not in ("/healthz",):
            log_json("info", "http_request", request_id=self._req_id, method=self.command, path=self._path_only, status=self._resp_status, latency_ms=ms, user_id=self._user_id, ip=self._client_ip())

    def do_GET(self):
        self._begin_req()
        try:
            self._handle_get()
        except Exception as exc:
            log_json("error", "unhandled_get_error", request_id=self._req_id, path=self._path_only, error=str(exc))
            self._send_json(500, {"ok": False, "error": "Internal server error"})
        finally:
            self._end_req()

    def _handle_get(self):
        path = self._path_only
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)

        if path == "/healthz":
            self._send_json(200, {"ok": True, "status": "alive", "uptime_s": round(time.time() - START_TIME, 1)})
            return

        if path == "/readyz":
            checks = {"chat_db": False, "swarm_db": False, "disk": False}
            try:
                with db_conn(CHAT_DB) as c:
                    c.execute("SELECT 1").fetchone()
                checks["chat_db"] = True
            except Exception:
                pass
            try:
                with db_conn(SWARM_DB) as c:
                    c.execute("SELECT 1").fetchone()
                checks["swarm_db"] = True
            except Exception:
                pass
            try:
                free = shutil.disk_usage(str(OUTPUTS_DIR)).free
                checks["disk"] = free >= 50 * 1024 * 1024
            except Exception:
                pass
            ok = all(checks.values())
            self._send_json(200 if ok else 503, {"ok": ok, "checks": checks})
            return

        if path in ("/", "/index.html"):
            self._send_bytes(200, _read_static_cached("index.html", HTML_CACHE), "text/html; charset=utf-8", compressible=True)
            return

        if path == "/worker.py":
            self._send_bytes(200, _read_static_cached("worker.py", WORKER_CACHE), "text/x-python; charset=utf-8", compressible=True)
            return

        if path == "/api/auth/me":
            u = self._get_session_user()
            ucount = _user_count()
            self._send_json(200, {
                "ok": True,
                "auth_required": True,
                "bootstrap_needed": ucount == 0,
                "authenticated": bool(u),
                "register_enabled": (not GPUUU_DISABLE_REGISTER) or ucount == 0,
                "user": {"id": u["id"], "username": u["username"], "role": u["role"]} if u else None,
                "csrf_token": u["csrf_token"] if u else "",
            })
            return

        if path == "/api/swarm/next":
            if not self._check_rate("swarm", 180) or not self._require_worker_token():
                return
            worker_id = (qs.get("worker_id") or ["worker"])[0][:64]
            now = time.time()
            with SWARM_LOCK, db_conn(SWARM_DB) as conn:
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

        if not self._check_rate("api_get", 180):
            return

        if path == "/v1/models":
            if not self._require_api_key():
                return
            self._send_json(200, {
                "object": "list",
                "data": [{"id": m, "object": "model", "owned_by": "gpuuu"} for m in sorted(ALLOWED_MODELS)],
            })
            return

        user = self._require_auth()
        if not user:
            return

        if path == "/api/conversations":
            q = (qs.get("q") or [""])[0].strip()[:80]
            limit = _clamp_int((qs.get("limit") or ["25"])[0], 25, 1, 100)
            offset = _clamp_int((qs.get("offset") or ["0"])[0], 0, 0, 100000)
            where = []
            params = []
            if user["role"] != "admin":
                where.append("owner_id = ?")
                params.append(user["id"])
            if q:
                where.append("title LIKE ?")
                params.append(f"%{q}%")
            where_sql = ("WHERE " + " AND ".join(where)) if where else ""
            with CHAT_LOCK, db_conn(CHAT_DB) as conn:
                total = conn.execute(f"SELECT COUNT(*) FROM conversations {where_sql}", params).fetchone()[0]
                rows = [
                    dict(r)
                    for r in conn.execute(
                        f"SELECT id, title, profile, model, owner_id, updated_at FROM conversations {where_sql} ORDER BY updated_at DESC LIMIT ? OFFSET ?",
                        [*params, limit, offset],
                    ).fetchall()
                ]
            self._send_json(200, {"ok": True, "conversations": rows, "total": total, "limit": limit, "offset": offset, "has_more": (offset + len(rows)) < total})
            return

        if path == "/api/conversations/get":
            cid = (qs.get("id") or [""])[0].strip()[:64]
            limit = _clamp_int((qs.get("limit") or ["50"])[0], 50, 1, 200)
            offset = _clamp_int((qs.get("offset") or ["0"])[0], 0, 0, 100000)
            with CHAT_LOCK, db_conn(CHAT_DB) as conn:
                conv = conn.execute("SELECT * FROM conversations WHERE id=?", (cid,)).fetchone()
                if not conv:
                    self._send_json(404, {"ok": False, "error": "Conversation not found"})
                    return
                if user["role"] != "admin" and conv["owner_id"] != user["id"]:
                    self._send_json(404, {"ok": False, "error": "Conversation not found"})
                    return
                total = conn.execute("SELECT COUNT(*) FROM chat_messages WHERE conv_id=?", (cid,)).fetchone()[0]
                msgs = [dict(r) for r in conn.execute("SELECT * FROM chat_messages WHERE conv_id=? ORDER BY id ASC LIMIT ? OFFSET ?", (cid, limit, offset)).fetchall()]
            for m in msgs:
                mj = m.pop("media_json", "")
                sj = m.pop("sources_json", "")
                try:
                    m["media"] = json.loads(mj) if mj else None
                except Exception:
                    m["media"] = None
                try:
                    m["sources"] = json.loads(sj) if sj else []
                except Exception:
                    m["sources"] = []
            self._send_json(200, {"ok": True, "conversation": dict(conv), "messages": msgs, "total": total, "has_more": (offset + len(msgs)) < total})
            return

        if path == "/api/admin/users":
            if user["role"] != "admin":
                self._send_json(403, {"ok": False, "error": "Forbidden: admin only"})
                return
            with CHAT_LOCK, db_conn(CHAT_DB) as conn:
                rows = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT id, username, role, created_at, (SELECT COUNT(*) FROM auth_sessions s WHERE s.user_id = users.id) AS active_sessions FROM users ORDER BY created_at ASC"
                    ).fetchall()
                ]
            self._send_json(200, {"ok": True, "users": rows})
            return

        if path == "/api/drive/config":
            cfg = get_drive_config()
            if user["role"] != "admin":
                cfg = {"folder_id": "", "folder_url": "", "owner_profile": "", "configured": bool(cfg.get("folder_id"))}
            self._send_json(200, {"ok": True, **cfg})
            return

        if path == "/api/outputs":
            limit = _clamp_int((qs.get("limit") or ["25"])[0], 25, 1, 100)
            offset = _clamp_int((qs.get("offset") or ["0"])[0], 0, 0, 100000)
            owners = get_output_owners_map()
            all_files = [
                f for f in list_outputs_cached()
                if user["role"] == "admin" or owners.get(f["name"], "") == user["id"]
            ]
            page = all_files[offset:offset + limit]
            self._send_json(200, {"ok": True, "files": page, "total": len(all_files), "limit": limit, "offset": offset, "has_more": (offset + len(page)) < len(all_files)})
            return

        if path.startswith("/outputs/"):
            fname = os.path.basename(urllib.parse.unquote(path[len("/outputs/"):]))
            if not fname or fname in (".", ".."):
                self._send_json(404, {"error": "File not found"})
                return
            owners = get_output_owners_map()
            if user["role"] != "admin" and owners.get(fname, "") != user["id"]:
                self._send_json(404, {"error": "File not found"})
                return
            fpath = OUTPUTS_DIR / fname
            if not fpath.is_file() or fpath.resolve().parent != OUTPUTS_DIR.resolve():
                self._send_json(404, {"error": "File not found"})
                return
            ctype, _ = mimetypes.guess_type(str(fpath))
            ext = fpath.suffix.lower()
            is_media = ext in SAFE_MEDIA_EXTS
            data = fpath.read_bytes()
            self._send_bytes(
                200,
                data,
                ctype or "application/octet-stream",
                compressible=not is_media,
                is_attachment=not is_media,
                filename=fname,
            )
            return

        if path == "/api/profiles":
            meta_list = list_accessible_profiles(user)
            accounts = [
                {
                    "name": m["name"],
                    "owner_id": m["owner_id"],
                    "owner_name": m["owner_name"],
                    "is_owner": m["is_owner"],
                    "shared_pool": m["shared_pool"],
                    "enabled": m["enabled"],
                    "private_to_owner": bool(m.get("private_to_owner")),
                    "has_key": has_profile_key(m["name"]) if not m.get("private_to_owner") else False,
                    "specs": load_cached_specs(m["name"]) if not m.get("private_to_owner") else {"tier": "Private", "balance": "—", "active_sessions": 0, "gpu": "Hidden"},
                    "lock": get_session_lock_info(m["name"], ""),
                }
                for m in meta_list
            ]
            self._send_json(200, {"profiles": [a["name"] for a in accounts if not a["private_to_owner"]], "accounts": accounts})
            return

        if path == "/api/profiles/export-key":
            log_json("warning", "blocked_export_key_attempt", user_id=user["id"], request_id=self._req_id)
            self._send_json(403, {"ok": False, "error": "OAuth key export over HTTP is disabled for security"})
            return

        if path == "/api/status":
            profile = safe_profile((qs.get("profile") or ["default"])[0])
            if not can_user_use_profile(user, profile):
                self._send_json(403, {"ok": False, "error": "Forbidden: you do not have access to this profile"})
                return
            force = (qs.get("refresh") or ["0"])[0] == "1"
            cached = load_cached_specs(profile)
            age = time.time() - (cached.get("updated_at") or 0)
            if not force and cached.get("updated_at") and age < SPECS_CACHE_TTL:
                self._send_json(200, {
                    "profile": profile,
                    "has_key": cached.get("has_key", False),
                    "specs": cached,
                    "cached": True,
                    "lock": get_session_lock_info(profile, ""),
                    "usage": {"ok": True, "output": f"Cached ({int(age)}s ago): {cached.get('balance')}"},
                    "sessions": {"ok": True, "output": f"Cached: {cached.get('active_sessions', 0)} active ({cached.get('gpu', 'None')})"},
                })
                return
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f_u = pool.submit(run_colab, ["usage"], profile, 20)
                f_s = pool.submit(run_colab, ["sessions"], profile, 20)
                usage = f_u.result()
                sessions = f_s.result()
            specs = parse_account_specs(usage, sessions, profile=profile)
            self._send_json(200, {
                "profile": profile,
                "has_key": specs["has_key"],
                "specs": specs,
                "cached": False,
                "lock": get_session_lock_info(profile, ""),
                "usage": usage,
                "sessions": sessions,
            })
            return

        if path in ("/api/media/status", "/api/deepseek/setup/status"):
            job_id = (qs.get("job_id") or [""])[0].strip()[:32]
            kind = "media" if path == "/api/media/status" else "setup"
            job = get_job(job_id, kind=kind)
            if not job or (user["role"] != "admin" and job["owner_id"] != user["id"]):
                self._send_json(404, {"ok": False, "output": "Job not found"})
                return
            self._send_json(200, job)
            return

        if path == "/api/swarm/state":
            limit = _clamp_int((qs.get("limit") or ["25"])[0], 25, 1, 100)
            offset = _clamp_int((qs.get("offset") or ["0"])[0], 0, 0, 100000)
            now = time.time()
            with SWARM_LOCK, db_conn(SWARM_DB) as conn:
                conn.execute(
                    "UPDATE swarm_tasks SET status='pending', worker_id='', lease_until=0, updated_at=? WHERE status='running' AND lease_until < ?",
                    (now, now),
                )
                if user["role"] == "admin":
                    total = conn.execute("SELECT COUNT(*) FROM swarm_tasks").fetchone()[0]
                    tasks = [dict(r) for r in conn.execute("SELECT * FROM swarm_tasks ORDER BY id DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()]
                    workers = [dict(r) for r in conn.execute("SELECT * FROM swarm_workers ORDER BY last_seen DESC LIMIT 100").fetchall()]
                else:
                    total = conn.execute("SELECT COUNT(*) FROM swarm_tasks WHERE owner_id=?", (user["id"],)).fetchone()[0]
                    tasks = [dict(r) for r in conn.execute("SELECT * FROM swarm_tasks WHERE owner_id=? ORDER BY id DESC LIMIT ? OFFSET ?", (user["id"], limit, offset)).fetchall()]
                    workers = []
            for w in workers:
                w["online"] = (now - w["last_seen"]) < 30
            self._send_json(200, {"tasks": tasks, "workers": workers, "total": total, "has_more": (offset + len(tasks)) < total})
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        self._begin_req()
        try:
            self._handle_post()
        except Exception as exc:
            log_json("error", "unhandled_post_error", request_id=self._req_id, path=self._path_only, error=str(exc))
            self._send_json(500, {"ok": False, "error": "Internal server error"})
        finally:
            self._end_req()

    def _read_json_body(self, max_bytes=MAX_BODY_BYTES):
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            self._send_json(411, {"ok": False, "output": "Chunked transfer encoding not supported"})
            return None
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError:
            self._send_json(400, {"ok": False, "output": "Invalid Content-Length"})
            return None
        if length < 0:
            self._send_json(400, {"ok": False, "output": "Invalid Content-Length"})
            return None
        if length > max_bytes:
            self._send_json(413, {"ok": False, "output": f"Payload exceeds {max_bytes} bytes limit"})
            return None
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json(400, {"ok": False, "output": "Invalid JSON"})
            return None
        if not isinstance(data, dict):
            self._send_json(400, {"ok": False, "output": "JSON body must be an object"})
            return None
        return data

    def _handle_post(self):
        path = self._path_only

        # Pre-check auth rate limits and body caps before reading large payloads
        if path in ("/api/auth/register", "/api/auth/login"):
            if not self._check_rate("auth", 10):
                return
            data = self._read_json_body(max_bytes=MAX_AUTH_BODY_BYTES)
            if data is None:
                return
        elif path == "/api/auth/logout":
            user = self._get_session_user()
            if user and not self._check_origin_csrf(user):
                return
            _delete_auth_session(self._get_cookie_token())
            log_json("info", "auth_logout", ip=self._client_ip(), request_id=self._req_id)
            self._send_json(200, {"ok": True}, extra_headers=[self._make_cookie_header("", max_age=0)])
            return
        elif path == "/api/swarm/result":
            if not self._check_rate("swarm", 180) or not self._require_worker_token():
                return
            data = self._read_json_body(max_bytes=256 * 1024)
            if data is None:
                return
        elif path == "/v1/chat/completions":
            if not self._check_rate("gen", 30) or not self._require_api_key():
                return
            data = self._read_json_body()
            if data is None:
                return
        else:
            # Verify authentication before allocating memory for large request bodies
            if not self._get_session_user():
                self._send_json(401, {"ok": False, "error": "Authentication required"})
                return
            data = self._read_json_body()
            if data is None:
                return

        # ----- Public Auth Endpoints -----
        if path == "/api/auth/register":
            username = (data.get("username") or "").strip()
            password = data.get("password") or ""
            if not USERNAME_RE.match(username):
                self._send_json(400, {"ok": False, "output": "Username must be 3-32 chars (letters, digits, _, ., -)"})
                return
            if not isinstance(password, str) or len(password) < 8 or len(password) > 256:
                self._send_json(400, {"ok": False, "output": "Password must be 8-256 characters"})
                return
            # Compute scrypt hash outside CHAT_LOCK so concurrent reads aren't stalled
            pw_hash = hash_password(password)
            with CHAT_LOCK, db_conn(CHAT_DB) as conn:
                ucount = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
                if ucount == 0:
                    if not (_is_loopback(self._client_ip()) or GPUUU_ALLOW_BOOTSTRAP):
                        self._send_json(403, {"ok": False, "output": "Initial admin bootstrap allowed only from localhost or GPUUU_ALLOW_BOOTSTRAP=1"})
                        return
                    role = "admin"
                else:
                    if GPUUU_DISABLE_REGISTER:
                        self._send_json(403, {"ok": False, "output": "Registration is disabled. Ask an admin to create your account."})
                        return
                    role = "viewer"
                if conn.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
                    self._send_json(409, {"ok": False, "output": "Username already exists"})
                    return
                uid = uuid.uuid4().hex[:12]
                conn.execute(
                    "INSERT INTO users (id, username, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
                    (uid, username, pw_hash, role, time.time()),
                )
                if ucount == 0:
                    # Claim legacy unowned rows strictly for the first bootstrap admin
                    conn.execute("UPDATE conversations SET owner_id=? WHERE owner_id=''", (uid,))
                    conn.execute("UPDATE output_files SET owner_id=? WHERE owner_id=''", (uid,))
                    conn.execute("UPDATE colab_profiles SET owner_id=? WHERE owner_id=''", (uid,))
            tok, csrf = _create_auth_session(uid)
            log_json("info", "auth_register", user_id=uid, role=role, ip=self._client_ip(), request_id=self._req_id)
            self._send_json(
                201,
                {"ok": True, "user": {"id": uid, "username": username, "role": role}, "csrf_token": csrf},
                extra_headers=[self._make_cookie_header(tok)],
            )
            return

        if path == "/api/auth/login":
            username = (data.get("username") or "").strip()
            password = data.get("password") or ""
            if not isinstance(password, str) or len(password) > 256:
                self._send_json(400, {"ok": False, "output": "Invalid username or password"})
                return
            ok_user, retry_u = RATE_LIMITER.allow(f"auth_user:{username.lower()[:32]}", 15, 60)
            if not ok_user:
                self._send_json(429, {"ok": False, "error": "Too many attempts for this account"}, extra_headers=[("Retry-After", str(retry_u))])
                return
            with CHAT_LOCK, db_conn(CHAT_DB) as conn:
                row = conn.execute("SELECT id, username, password_hash, role FROM users WHERE username=?", (username,)).fetchone()
            dummy = "scrypt$16384$8$1$AAAAAAAAAAAAAAAAAAAAAA==$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="
            valid = verify_password(password, row["password_hash"] if row else dummy)
            if not row or not valid:
                log_json("warning", "auth_login_fail", ip=self._client_ip(), request_id=self._req_id)
                self._send_json(401, {"ok": False, "output": "Invalid username or password"})
                return
            old_tok = self._get_cookie_token()
            _delete_auth_session(old_tok)
            tok, csrf = _create_auth_session(row["id"])
            log_json("info", "auth_login_ok", user_id=row["id"], role=row["role"], ip=self._client_ip(), request_id=self._req_id)
            self._send_json(
                200,
                {"ok": True, "user": {"id": row["id"], "username": row["username"], "role": row["role"]}, "csrf_token": csrf},
                extra_headers=[self._make_cookie_header(tok)],
            )
            return

        # ----- Token-Auth Machine Endpoints -----
        if path == "/api/swarm/result":
            task_id = data.get("task_id")
            worker_id = str(data.get("worker_id") or "")[:64]
            status = data.get("status") if data.get("status") in ("done", "failed") else "done"
            result = str(data.get("result") or "")[:65536]
            now = time.time()
            with SWARM_LOCK, db_conn(SWARM_DB) as conn:
                cur = conn.execute(
                    "UPDATE swarm_tasks SET status=?, result=?, lease_until=0, updated_at=? WHERE id=? AND worker_id=? AND status='running'",
                    (status, result, now, task_id, worker_id),
                )
                if cur.rowcount == 0:
                    self._send_json(409, {"ok": False, "error": "Task lease expired or owned by another worker"})
                    return
                if worker_id:
                    conn.execute(
                        "INSERT INTO swarm_workers (worker_id, last_seen, status) VALUES (?, ?, 'idle') ON CONFLICT(worker_id) DO UPDATE SET last_seen=excluded.last_seen, status='idle'",
                        (worker_id, now),
                    )
            self._send_json(200, {"ok": True})
            return

        if path == "/v1/chat/completions":
            model = (data.get("model") or "qwen3:14b").strip()
            if model not in ALLOWED_MODELS:
                model = "qwen3:14b"
            messages = data.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "messages array is required"}})
                return
            max_tokens = _clamp_int(data.get("max_tokens"), 20000, 1, 20000)
            if EXTERNAL_LLM_BASE_URL:
                ext = call_external_llm(model, messages, max_tokens=max_tokens)
                if ext and ext.get("ok"):
                    self._send_json(200, {
                        "id": f"chatcmpl-{uuid.uuid4().hex[:10]}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": model,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": ext["reply"]}, "finish_reason": "stop"}],
                    })
                    return
                self._send_json(502, {"error": {"message": (ext or {}).get("output", "External LLM error")}})
                return
            profile = safe_profile(data.get("profile") or "default")
            session = safe_session(data.get("session") or "")
            if profile == "default" and get_session_lock_info("default", "").get("locked"):
                for cand in list_profiles():
                    if not get_session_lock_info(cand, "").get("locked"):
                        profile = cand
                        break
            chat_payload = {
                "model": model,
                "messages": messages,
                "stream": False,
                "keep_alive": "30m",
                "options": {"num_predict": max_tokens},
            }
            if model.startswith("qwen3"):
                chat_payload["think"] = bool(data.get("think", False))
            payload_json = json.dumps(chat_payload)
            chat_code = f"""
import json, os, subprocess, time, urllib.request
os.environ["PATH"] = "/usr/local/bin:" + os.environ.get("PATH", "")
os.environ["OLLAMA_FLASH_ATTENTION"] = "1"
os.environ["OLLAMA_KV_CACHE_TYPE"] = "q8_0"
def _up():
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False
if not _up():
    subprocess.Popen(["ollama", "serve"], stdout=open("/tmp/ollama.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(15):
        if _up(): break
        time.sleep(1)
req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data={payload_json!r}.encode("utf-8"), headers={{"Content-Type": "application/json"}}, method="POST")
try:
    with urllib.request.urlopen(req, timeout=220) as resp:
        d = json.loads(resp.read().decode("utf-8"))
        print("__CHAT_JSON__" + json.dumps({{"ok": True, "reply": d.get("message", {{}}).get("content", "")}}))
except Exception as e:
    print("__CHAT_JSON__" + json.dumps({{"ok": False, "output": str(e)}}))
"""
            res = exec_python_on_colab(chat_code, profile=profile, session=session, timeout=240)
            for line in res.get("output", "").splitlines():
                if line.startswith("__CHAT_JSON__"):
                    try:
                        out_obj = json.loads(line[len("__CHAT_JSON__"):])
                        if out_obj.get("ok"):
                            self._send_json(200, {
                                "id": f"chatcmpl-{uuid.uuid4().hex[:10]}",
                                "object": "chat.completion",
                                "created": int(time.time()),
                                "model": model,
                                "choices": [{"index": 0, "message": {"role": "assistant", "content": out_obj.get("reply", "")}, "finish_reason": "stop"}],
                            })
                            return
                        self._send_json(500, {"error": {"message": out_obj.get("output", "Model error")}})
                        return
                    except Exception:
                        pass
            self._send_json(502, {"error": {"message": "Colab execution failed"}})
            return

        # ----- Authenticated Browser Endpoints (RBAC + CSRF) -----
        admin_only = {
            "/api/admin/users",
            "/api/drive/config",
            "/api/swarm/clear",
            "/api/action",
            "/api/chat",
        }
        editor_or_admin = {
            "/api/profiles/login",
            "/api/profiles/code",
            "/api/profiles/save-key",
            "/api/profiles/delete",
            "/api/profiles/share",
            "/api/session/release",
            "/api/conversations/save",
            "/api/conversations/delete",
            "/api/save-file",
            "/api/drive/save",
            "/api/swarm/dispatch",
            "/api/upload",
            "/api/deepseek/setup",
            "/api/deepseek/chat",
            "/api/media/image",
            "/api/media/audio",
            "/api/media/video",
        }
        if path in admin_only:
            user = self._require_auth(roles={"admin"}, check_csrf=True)
        elif path in editor_or_admin:
            user = self._require_auth(roles={"admin", "editor"}, check_csrf=True)
        else:
            self._send_json(404, {"error": "Not found"})
            return
        if not user:
            return

        rate_bucket, rate_limit = ("auth", 10) if path in ("/api/profiles/login", "/api/profiles/code") else (
            ("gen", 30) if path.startswith("/api/media/") or path.startswith("/api/deepseek/") else ("api_post", 90)
        )
        if not self._check_rate(rate_bucket, rate_limit):
            return

        raw_profile = str(data.get("profile") or "default").strip()
        if raw_profile == "auto":
            profile = pick_pool_profile(user) or "default"
        else:
            profile = safe_profile(raw_profile)
        session = safe_session(data.get("session") or "")
        owner_id = user["id"]

        if path == "/api/admin/users":
            action = str(data.get("action") or "").strip()
            if action == "create":
                uname = str(data.get("username") or "").strip()
                pw = str(data.get("password") or "")
                role = str(data.get("role") or "editor").strip()
                if not USERNAME_RE.match(uname):
                    self._send_json(400, {"ok": False, "output": "Username must be 3-32 chars"})
                    return
                if len(pw) < 8 or len(pw) > 256:
                    self._send_json(400, {"ok": False, "output": "Password must be 8-256 chars"})
                    return
                if role not in ("admin", "editor", "viewer"):
                    self._send_json(400, {"ok": False, "output": "Invalid role"})
                    return
                pw_hash = hash_password(pw)
                uid = uuid.uuid4().hex[:12]
                with CHAT_LOCK, db_conn(CHAT_DB) as conn:
                    if conn.execute("SELECT 1 FROM users WHERE username=?", (uname,)).fetchone():
                        self._send_json(409, {"ok": False, "output": "Username already exists"})
                        return
                    conn.execute(
                        "INSERT INTO users (id, username, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
                        (uid, uname, pw_hash, role, time.time()),
                    )
                log_json("info", "admin_user_create", admin_id=owner_id, target_user=uid, role=role, request_id=self._req_id)
                self._send_json(201, {"ok": True, "user": {"id": uid, "username": uname, "role": role}})
                return
            if action == "set_role":
                tid = str(data.get("user_id") or "").strip()
                role = str(data.get("role") or "").strip()
                if role not in ("admin", "editor", "viewer"):
                    self._send_json(400, {"ok": False, "output": "Invalid role"})
                    return
                with CHAT_LOCK, db_conn(CHAT_DB) as conn:
                    cur = conn.execute("UPDATE users SET role=? WHERE id=?", (role, tid))
                    if cur.rowcount == 0:
                        self._send_json(404, {"ok": False, "output": "User not found"})
                        return
                    # Force re-auth on privilege change
                    conn.execute("DELETE FROM auth_sessions WHERE user_id=?", (tid,))
                log_json("info", "admin_user_role", admin_id=owner_id, target_user=tid, role=role, request_id=self._req_id)
                self._send_json(200, {"ok": True})
                return
            if action == "revoke":
                tid = str(data.get("user_id") or "").strip()
                with CHAT_LOCK, db_conn(CHAT_DB) as conn:
                    conn.execute("DELETE FROM auth_sessions WHERE user_id=?", (tid,))
                log_json("info", "admin_user_revoke", admin_id=owner_id, target_user=tid, request_id=self._req_id)
                self._send_json(200, {"ok": True})
                return
            if action == "reset_password":
                tid = str(data.get("user_id") or "").strip()
                pw = str(data.get("password") or "")
                if len(pw) < 8 or len(pw) > 256:
                    self._send_json(400, {"ok": False, "output": "Password must be 8-256 chars"})
                    return
                pw_hash = hash_password(pw)
                with CHAT_LOCK, db_conn(CHAT_DB) as conn:
                    cur = conn.execute("UPDATE users SET password_hash=? WHERE id=?", (pw_hash, tid))
                    if cur.rowcount == 0:
                        self._send_json(404, {"ok": False, "output": "User not found"})
                        return
                    conn.execute("DELETE FROM auth_sessions WHERE user_id=?", (tid,))
                log_json("info", "admin_user_pw_reset", admin_id=owner_id, target_user=tid, request_id=self._req_id)
                self._send_json(200, {"ok": True})
                return
            self._send_json(400, {"ok": False, "output": "Unknown user action"})
            return

        if path == "/api/session/release":
            if not can_user_use_profile(user, profile):
                self._send_json(403, {"ok": False, "output": "Forbidden: profile access denied"})
                return
            ok, msg = release_session_lock(profile, session, owner_id, is_admin=(user["role"] == "admin"))
            self._send_json(200 if ok else 409, {"ok": ok, "output": msg, "lock": get_session_lock_info(profile, session)})
            return

        if path == "/api/conversations/save":
            cid = re.sub(r"[^a-zA-Z0-9_-]", "", (data.get("id") or uuid.uuid4().hex[:10]).strip())[:64] or uuid.uuid4().hex[:10]
            title = str(data.get("title") or "New Chat").strip()[:80]
            model = str(data.get("model") or "").strip()[:64]
            role = str(data.get("role") or "").strip()
            if role and role not in ("user", "assistant", "system"):
                self._send_json(400, {"ok": False, "output": "Invalid message role"})
                return
            content = str(data.get("content") or "")[:100000]
            badge = str(data.get("badge") or "").strip()[:64]
            is_err = 1 if data.get("is_err") else 0
            media_json = json.dumps(data.get("media")) if isinstance(data.get("media"), dict) else ""
            sources_json = json.dumps(data.get("sources")) if isinstance(data.get("sources"), list) else ""
            now = time.time()
            with CHAT_LOCK, db_conn(CHAT_DB) as conn:
                existing = conn.execute("SELECT owner_id FROM conversations WHERE id=?", (cid,)).fetchone()
                if existing and user["role"] != "admin" and existing["owner_id"] != owner_id:
                    self._send_json(404, {"ok": False, "output": "Conversation not found"})
                    return
                conn.execute(
                    """INSERT INTO conversations (id, title, profile, model, owner_id, updated_at) VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT(id) DO UPDATE SET title=COALESCE(NULLIF(excluded.title,'New Chat'), conversations.title),
                       profile=excluded.profile, model=excluded.model, updated_at=excluded.updated_at""",
                    (cid, title, profile, model, owner_id, now),
                )
                if role and (content or media_json):
                    conn.execute(
                        "INSERT INTO chat_messages (conv_id, role, content, badge, is_err, media_json, sources_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (cid, role, content, badge, is_err, media_json, sources_json, now),
                    )
            self._send_json(200, {"ok": True, "id": cid})
            return

        if path == "/api/conversations/delete":
            cid = (data.get("id") or "").strip()[:64]
            with CHAT_LOCK, db_conn(CHAT_DB) as conn:
                existing = conn.execute("SELECT owner_id FROM conversations WHERE id=?", (cid,)).fetchone()
                if not existing or (user["role"] != "admin" and existing["owner_id"] != owner_id):
                    self._send_json(404, {"ok": False, "output": "Conversation not found"})
                    return
                conn.execute("DELETE FROM chat_messages WHERE conv_id=?", (cid,))
                conn.execute("DELETE FROM conversations WHERE id=?", (cid,))
            self._send_json(200, {"ok": True})
            return

        if path == "/api/save-file":
            content = data.get("content")
            if content is None:
                self._send_json(400, {"ok": False, "output": "Content is required"})
                return
            safe_name, _ = save_file_local(data.get("filename"), str(content), owner_id=owner_id)
            self._send_json(200, {"ok": True, "filename": safe_name, "url": f"/outputs/{safe_name}"})
            return

        if path == "/api/drive/config":
            cfg = save_drive_config(data.get("folder") or "", data.get("owner_profile") or profile)
            log_json("info", "admin_drive_config", user_id=owner_id, request_id=self._req_id)
            self._send_json(200, {"ok": True, **cfg})
            return

        if path == "/api/drive/save":
            content = data.get("content")
            if content is None:
                self._send_json(400, {"ok": False, "output": "Content is required"})
                return
            safe_name, _ = save_file_local(data.get("filename"), str(content), owner_id=owner_id)
            cfg = get_drive_config()
            if user["role"] == "admin":
                folder_id = _extract_drive_folder_id(data.get("folder_id") or cfg.get("folder_id") or "")
                drive_prof = safe_profile(cfg.get("owner_profile") or profile)
            else:
                if not can_user_use_profile(user, profile):
                    self._send_json(403, {"ok": False, "output": "Forbidden: connect your own Google account first"})
                    return
                folder_id = _extract_drive_folder_id(cfg.get("folder_id") or "")
                drive_prof = profile
            drv = upload_to_google_drive(safe_name, str(content), profile=drive_prof, folder_id=folder_id)
            if not drv.get("ok"):
                self._send_json(200, {"ok": False, "filename": safe_name, "url": f"/outputs/{safe_name}", "output": drv.get("output", "Drive upload failed")})
                return
            self._send_json(200, {"ok": True, "filename": safe_name, "url": f"/outputs/{safe_name}", "drive_url": drv["drive_url"], "file_id": drv["file_id"]})
            return

        if path == "/api/swarm/dispatch":
            goal = str(data.get("goal") or "").strip()[:16000]
            model = str(data.get("model") or "qwen2.5-coder:14b").strip()
            if model not in ALLOWED_MODELS:
                model = "qwen2.5-coder:14b"
            subtasks = [s.strip()[:8000] for s in (data.get("subtasks") or []) if isinstance(s, str) and s.strip()][:50]
            if not subtasks and goal:
                subtasks = [line.strip()[:8000] for line in goal.splitlines() if line.strip()][:50]
            if not subtasks:
                self._send_json(400, {"ok": False, "output": "No tasks provided"})
                return
            now = time.time()
            created_ids = []
            with SWARM_LOCK, db_conn(SWARM_DB) as conn:
                for p in subtasks:
                    cur = conn.execute(
                        "INSERT INTO swarm_tasks (goal, prompt, model, status, owner_id, created_at, updated_at) VALUES (?, ?, ?, 'pending', ?, ?, ?)",
                        (goal, p, model, owner_id, now, now),
                    )
                    created_ids.append(cur.lastrowid)
            self._send_json(200, {"ok": True, "created_ids": created_ids, "count": len(created_ids)})
            return

        if path == "/api/swarm/clear":
            with SWARM_LOCK, db_conn(SWARM_DB) as conn:
                conn.execute("DELETE FROM swarm_tasks")
            log_json("info", "admin_swarm_clear", user_id=owner_id, request_id=self._req_id)
            self._send_json(200, {"ok": True})
            return

        if path == "/api/profiles/share":
            meta = get_profile_meta(profile)
            if not meta:
                self._send_json(404, {"ok": False, "output": "Profile not found"})
                return
            is_owner = meta["owner_id"] == owner_id
            if not is_owner and user["role"] != "admin":
                self._send_json(403, {"ok": False, "output": "Only the profile owner can change sharing consent"})
                return
            with CHAT_LOCK, db_conn(CHAT_DB) as conn:
                if "shared_pool" in data:
                    if not is_owner and not (user["role"] == "admin" and meta["owner_id"] == ""):
                        self._send_json(403, {"ok": False, "output": "Only the owner can opt their account into the shared pool"})
                        return
                    conn.execute("UPDATE colab_profiles SET shared_pool=? WHERE name=?", (1 if data["shared_pool"] else 0, profile))
                if "enabled" in data and (is_owner or user["role"] == "admin"):
                    conn.execute("UPDATE colab_profiles SET enabled=? WHERE name=?", (1 if data["enabled"] else 0, profile))
            log_json("info", "profile_share_update", user_id=owner_id, profile=profile, request_id=self._req_id)
            self._send_json(200, {"ok": True, "profile": get_profile_meta(profile)})
            return

        if path == "/api/profiles/login":
            existing_meta = get_profile_meta(profile)
            if existing_meta and existing_meta["owner_id"] not in ("", owner_id) and user["role"] != "admin":
                self._send_json(409, {"ok": False, "output": "Profile label already belongs to another user"})
                return
            if profile == "default" and user["role"] != "admin":
                self._send_json(403, {"ok": False, "output": "Only admin can manage the default profile"})
                return
            shared_opt = bool(data.get("shared_pool", False))
            with PENDING_OAUTH_LOCK:
                if profile in PENDING_OAUTH:
                    try:
                        PENDING_OAUTH[profile]["proc"].kill()
                    except Exception:
                        pass
                env, extra = profile_env_and_args(profile)
                proc = subprocess.Popen(
                    [_colab_bin(), *extra, "--auth=oauth2", "usage"],
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                line_q = queue.Queue()

                def _pump():
                    try:
                        for ln in proc.stdout:
                            line_q.put(ln)
                    finally:
                        line_q.put(None)

                threading.Thread(target=_pump, daemon=True).start()
                PENDING_OAUTH[profile] = {"proc": proc, "owner_id": owner_id, "shared_pool": shared_opt, "queue": line_q}
            url_found = ""
            lines = []
            deadline = time.time() + 10
            while time.time() < deadline:
                remaining = max(0.1, deadline - time.time())
                try:
                    line = line_q.get(timeout=remaining)
                except queue.Empty:
                    break
                if line is None:
                    break
                lines.append(line.strip())
                m = re.search(r"https://accounts\.google\.com/\S+", line)
                if m:
                    url_found = m.group(0)
                    break
                if "Current balance:" in line:
                    register_profile_meta(profile, owner_id, shared_pool=shared_opt)
                    with PENDING_OAUTH_LOCK:
                        PENDING_OAUTH.pop(profile, None)
                    self._send_json(200, {"ok": True, "already_logged_in": True, "output": "\n".join(lines)})
                    return
            if not url_found:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass
                with PENDING_OAUTH_LOCK:
                    PENDING_OAUTH.pop(profile, None)
            log_json("info", "oauth_start", user_id=owner_id, profile=profile, request_id=self._req_id)
            self._send_json(200, {"ok": bool(url_found), "url": url_found, "output": "\n".join(lines)})
            return

        if path == "/api/profiles/code":
            code = str(data.get("code") or "").strip()
            if not code:
                self._send_json(400, {"ok": False, "output": "Authorization code is required"})
                return
            with PENDING_OAUTH_LOCK:
                entry = PENDING_OAUTH.get(profile)
            if not entry or entry["owner_id"] != owner_id:
                self._send_json(400, {"ok": False, "output": "No active login flow for this profile. Click Sign in first."})
                return
            proc = entry["proc"]
            if proc.poll() is not None:
                with PENDING_OAUTH_LOCK:
                    PENDING_OAUTH.pop(profile, None)
                self._send_json(400, {"ok": False, "output": "Login process exited. Start again."})
                return
            try:
                out, _ = proc.communicate(input=code + "\n", timeout=30)
                ok = proc.returncode == 0
                if ok:
                    register_profile_meta(profile, owner_id, shared_pool=entry["shared_pool"])
                    k = get_profile_key(profile)
                    if k:
                        save_profile_key(profile, k)
                log_json("info", "oauth_finish", user_id=owner_id, profile=profile, ok=ok, request_id=self._req_id)
                self._send_json(200, {"ok": ok, "output": (out or "").strip()})
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass
                self._send_json(504, {"ok": False, "output": "OAuth exchange timed out"})
            except Exception:
                self._send_json(500, {"ok": False, "output": "OAuth exchange failed"})
            finally:
                with PENDING_OAUTH_LOCK:
                    PENDING_OAUTH.pop(profile, None)
            return

        if path == "/api/profiles/save-key":
            meta = get_profile_meta(profile)
            if (meta and meta["owner_id"] not in ("", owner_id) and user["role"] != "admin") or (profile == "default" and user["role"] != "admin"):
                self._send_json(403, {"ok": False, "output": "Forbidden: cannot overwrite another user's profile"})
                return
            key_val = str(data.get("key") or "").strip()
            ok, msg = save_profile_key(profile, key_val)
            if not ok:
                self._send_json(400, {"ok": False, "output": msg})
                return
            register_profile_meta(profile, owner_id, shared_pool=bool(data.get("shared_pool", False)))
            usage = run_colab(["usage"], profile=profile, timeout=20)
            sessions = run_colab(["sessions"], profile=profile, timeout=20)
            specs = parse_account_specs(usage, sessions, profile=profile)
            log_json("info", "profile_save_key", user_id=owner_id, profile=profile, request_id=self._req_id)
            self._send_json(200, {"ok": True, "profile": profile, "output": msg, "specs": specs})
            return

        if path == "/api/profiles/delete":
            if profile == "default":
                self._send_json(400, {"ok": False, "output": "Cannot delete default profile"})
                return
            meta = get_profile_meta(profile)
            if not meta or (meta["owner_id"] != owner_id and user["role"] != "admin"):
                self._send_json(404, {"ok": False, "output": "Profile not found"})
                return
            pdir = PROFILES_DIR / profile
            if pdir.exists() and pdir.resolve().parent == PROFILES_DIR.resolve():
                shutil.rmtree(pdir, ignore_errors=True)
            with CHAT_LOCK, db_conn(CHAT_DB) as conn:
                conn.execute("DELETE FROM colab_profiles WHERE name=?", (profile,))
            with SPECS_CACHE_LOCK:
                SPECS_CACHE.pop(profile, None)
            log_json("info", "profile_delete", user_id=owner_id, profile=profile, request_id=self._req_id)
            self._send_json(200, {"ok": True, "output": f"Deleted {profile}"})
            return

        # Enforce consent-based profile authorization before locking/executing
        use_external_chat = (path == "/api/deepseek/chat" and bool(EXTERNAL_LLM_BASE_URL))
        if not use_external_chat and path in (
            "/api/upload", "/api/deepseek/setup", "/api/deepseek/chat",
            "/api/media/image", "/api/media/audio", "/api/media/video", "/api/action", "/api/chat"
        ):
            if not can_user_use_profile(user, profile):
                self._send_json(403, {"ok": False, "output": "Forbidden: profile is private to its owner or disabled"})
                return
        requires_lock = (
            not use_external_chat
            and (
                path in ("/api/upload", "/api/deepseek/setup", "/api/deepseek/chat", "/api/media/image", "/api/media/audio", "/api/media/video", "/api/chat")
                or (path == "/api/action" and data.get("action") in ("new_t4", "new_cpu", "stop_all"))
            )
        )
        if requires_lock:
            ok_lock, lock_err = acquire_session_lock(profile, session, owner_id)
            if not ok_lock:
                self._send_json(409, {"ok": False, "locked": True, "output": lock_err, "lock": get_session_lock_info(profile, session)})
                return

        async_handed_off = False
        try:
            async_handed_off = bool(self._handle_session_post(path, data, profile, session, owner_id, use_external_chat))
        finally:
            if requires_lock and not async_handed_off:
                finish_session_op(profile, session, owner_id)

    def _handle_session_post(self, path, data, profile, session, owner_id, use_external_chat):
        if path == "/api/action":
            action = str(data.get("action") or "")
            if action == "new_t4":
                args = ["new", "--gpu", "T4"] + (["-s", session] if session else [])
                res = run_colab(args, profile=profile, timeout=90)
            elif action == "new_cpu":
                args = ["new"] + (["-s", session] if session else [])
                res = run_colab(args, profile=profile, timeout=90)
            elif action == "sessions":
                res = run_colab(["sessions"], profile=profile, timeout=20)
            elif action == "usage":
                res = run_colab(["usage"], profile=profile, timeout=20)
            elif action == "stop_all":
                res = run_colab(["stop", "--all"], profile=profile, timeout=30)
            else:
                self._send_json(400, {"ok": False, "output": f"Unknown action: {action}"})
                return False
            log_json("info", "admin_action", user_id=owner_id, action=action, profile=profile, ok=res.get("ok"), request_id=self._req_id)
            self._send_json(200, res)
            return False

        if path == "/api/upload":
            filename = re.sub(r"[^a-zA-Z0-9._-]", "_", os.path.basename(str(data.get("filename") or "upload.bin").strip()))[:120] or "upload.bin"
            content_b64 = data.get("content_b64") or ""
            try:
                raw_bytes = base64.b64decode(content_b64, validate=True)
            except Exception:
                self._send_json(400, {"ok": False, "output": "Invalid base64 payload"})
                return False
            if len(raw_bytes) > 10 * 1024 * 1024:
                self._send_json(413, {"ok": False, "output": "File exceeds 10 MB limit"})
                return False
            with tempfile.TemporaryDirectory() as tmpdir:
                local_path = os.path.join(tmpdir, filename)
                with open(local_path, "wb") as f:
                    f.write(raw_bytes)
                args = ["upload", local_path] + (["-s", session] if session else [])
                res = run_colab(args, profile=profile, timeout=90)
            self._send_json(200, res)
            return False

        if path == "/api/deepseek/setup":
            model = str(data.get("model") or "qwen3:14b").strip()
            if model not in ALLOWED_MODELS:
                self._send_json(400, {"ok": False, "output": f"Unsupported model: {model}"})
                return False
            job_id = create_job("setup", owner_id, stage="Checking Colab T4 GPU session...", percent=5, meta={"model": model, "profile": profile})

            def _run_setup():
                try:
                    ensured = ensure_t4_session(profile=profile, session=session)
                    if not ensured.get("ok"):
                        update_job(job_id, ok=False, done=True, percent=100, stage="Failed to start T4 session", output=ensured.get("output", ""))
                        return
                    update_job(job_id, percent=22, stage="T4 session ready · Checking GPU & Ollama...")
                    setup_code = f"""
import json, os, shutil, subprocess, time, urllib.request

def run(cmd):
    print(f"$ {{cmd}}", flush=True)
    p = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if p.stdout: print(p.stdout.strip(), flush=True)
    if p.stderr: print(p.stderr.strip(), flush=True)
    if p.returncode != 0: raise RuntimeError(f"Command failed ({{p.returncode}}): {{cmd}}")

print("STAGE:30:Inspecting T4 GPU & VRAM...", flush=True)
os.environ["PATH"] = "/usr/local/bin:" + os.environ.get("PATH", "")
os.environ["DEBIAN_FRONTEND"] = "noninteractive"
run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true")
missing_pkgs = [p for p, b in [("zstd", "zstd"), ("curl", "curl"), ("pciutils", "lspci"), ("lshw", "lshw")] if not shutil.which(b)]
if missing_pkgs:
    print(f"STAGE:38:Installing system dependencies ({{', '.join(missing_pkgs)}})...", flush=True)
    run("apt-get update -qq && apt-get install -y -qq --no-install-recommends ca-certificates " + " ".join(missing_pkgs))
if not shutil.which("ollama"):
    print("STAGE:45:Installing Ollama on Colab T4...", flush=True)
    run("curl -fsSL https://ollama.com/install.sh | sh")
def ollama_up():
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False
if not ollama_up():
    print("STAGE:55:Starting Ollama server...", flush=True)
    subprocess.Popen(["ollama", "serve"], stdout=open("/tmp/ollama.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(30):
        if ollama_up(): break
        time.sleep(1)
    else:
        raise RuntimeError("Ollama server failed to start (check /tmp/ollama.log)")
print("STAGE:65:Pulling {model} weights (1-3 min first time)...", flush=True)
for attempt in (1, 2):
    try:
        run("ollama pull {model}")
        break
    except RuntimeError:
        if attempt == 2: raise
        print("STAGE:70:Retrying model pull after transient error...", flush=True)
        time.sleep(3)
print("STAGE:92:Warming up {model} in T4 VRAM...", flush=True)
try:
    warm_req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps({{"model": "{model}", "messages": [{{"role": "user", "content": "hi"}}], "stream": False, "think": False, "keep_alive": "30m", "options": {{"num_predict": 1}}}}).encode("utf-8"),
        headers={{"Content-Type": "application/json"}},
        method="POST",
    )
    urllib.request.urlopen(warm_req, timeout=120).read()
except Exception:
    pass
print("STAGE:100:Model ready! You can start chatting.", flush=True)
print("MODEL_READY:{model}", flush=True)
"""
                    ok_run, out_text = _run_streaming_colab_job(job_id, setup_code, profile, session, timeout=300)
                    ready = ok_run and (f"MODEL_READY:{model}" in out_text)
                    update_job(
                        job_id,
                        ok=ready,
                        done=True,
                        percent=100 if ready else 90,
                        stage=f"{model} Ready · Start chatting!" if ready else "Setup failed",
                        output=out_text,
                    )
                except Exception as exc:
                    update_job(job_id, ok=False, done=True, stage="Setup error", output=str(exc))
                finally:
                    finish_session_op(profile, session, owner_id)

            BG_EXECUTOR.submit(_run_setup)
            self._send_json(202, {"ok": True, "job_id": job_id})
            return True

        if path == "/api/deepseek/chat":
            model = str(data.get("model") or "qwen2.5-coder:14b").strip()
            if model not in ALLOWED_MODELS:
                self._send_json(400, {"ok": False, "output": f"Unsupported model: {model}"})
                return False
            raw_msgs = data.get("messages")
            if not isinstance(raw_msgs, list) or not raw_msgs:
                self._send_json(400, {"ok": False, "output": "No messages provided"})
                return False
            messages = []
            for m in raw_msgs[-40:]:
                if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant"):
                    continue
                entry = {"role": m["role"], "content": str(m.get("content") or "")[:32000]}
                if isinstance(m.get("images"), list) and m["images"]:
                    entry["images"] = [str(x) for x in m["images"][:2]]
                messages.append(entry)
            if not messages:
                self._send_json(400, {"ok": False, "output": "No valid messages provided"})
                return False

            sources = []
            if data.get("web_search"):
                last_user = next((m for m in reversed(messages) if m.get("role") == "user"), None)
                if last_user and last_user.get("content"):
                    web_ctx, sources = fetch_web_context(last_user["content"])
                    if web_ctx:
                        messages[-1] = dict(last_user, content=f"[Live Web Context]\n{web_ctx}\n\n[User Question]\n{last_user['content']}")

            if use_external_chat:
                ext = call_external_llm(model, messages, max_tokens=20000)
                if ext and sources:
                    ext["sources"] = sources
                self._send_json(200 if (ext and ext.get("ok")) else 502, ext or {"ok": False, "output": "External backend error"})
                return False

            chat_payload = {
                "model": model,
                "messages": messages,
                "stream": False,
                "keep_alive": "30m",
                "options": {"num_predict": 20000},
            }
            if model.startswith("qwen3"):
                chat_payload["think"] = bool(data.get("think", False))
            payload_json = json.dumps(chat_payload)
            chat_code = f"""
import json, os, subprocess, time, urllib.request
os.environ["PATH"] = "/usr/local/bin:" + os.environ.get("PATH", "")
def _ollama_up():
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False
if not _ollama_up():
    subprocess.Popen(["ollama", "serve"], stdout=open("/tmp/ollama.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(15):
        if _ollama_up(): break
        time.sleep(1)
req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data={payload_json!r}.encode("utf-8"), headers={{"Content-Type": "application/json"}}, method="POST")
try:
    with urllib.request.urlopen(req, timeout=220) as resp:
        d = json.loads(resp.read().decode("utf-8"))
        print("__CHAT_JSON__" + json.dumps({{"ok": True, "reply": d.get("message", {{}}).get("content", "")}}))
except Exception as e:
    print("__CHAT_JSON__" + json.dumps({{"ok": False, "output": str(e)}}))
"""
            res = exec_python_on_colab(chat_code, profile=profile, session=session, timeout=240)
            for line in res.get("output", "").splitlines():
                if line.startswith("__CHAT_JSON__"):
                    try:
                        out_obj = json.loads(line[len("__CHAT_JSON__"):])
                        if sources:
                            out_obj["sources"] = sources
                        self._send_json(200, out_obj)
                        return False
                    except Exception:
                        pass
            self._send_json(200, {"ok": False, "output": res.get("output", "") or "No response from Colab"})
            return False

        if path == "/api/media/image":
            prompt = str(data.get("prompt") or "").strip()[:4000]
            img_model = str(data.get("image_model") or "sdxl-lightning").strip()
            aspect = str(data.get("aspect") or "1:1").strip()
            if not prompt:
                self._send_json(400, {"ok": False, "output": "Prompt is required"})
                return False
            if img_model not in ALLOWED_IMG_MODELS:
                self._send_json(400, {"ok": False, "output": f"Unsupported image model: {img_model}"})
                return False
            img_w, img_h = ALLOWED_ASPECTS.get(aspect, (1024, 1024))
            job_id = create_job("media", owner_id, stage="Starting Colab T4 session...", percent=5, meta={"type": "image", "model": img_model})

            def _run_img():
                try:
                    ensured = ensure_t4_session(profile=profile, session=session)
                    if not ensured.get("ok"):
                        update_job(job_id, ok=False, done=True, percent=100, stage="T4 session failed", output=ensured.get("output", ""))
                        return
                    update_job(job_id, percent=15, stage=f"Loading {img_model} on T4...")
                    remote_file = "/tmp/colab_out.png"
                    model_label, code = _build_image_code(img_model, prompt, img_w, img_h, remote_file)
                    ok_run, out_text = _run_streaming_colab_job(job_id, code, profile, session, timeout=420)
                    if not ok_run or "MEDIA_READY" not in out_text:
                        update_job(job_id, ok=False, done=True, stage="Image generation failed", output=out_text or "Failed")
                        return
                    update_job(job_id, percent=94, stage="Downloading image from Colab...")
                    local_name = f"img_{uuid.uuid4().hex[:8]}.png"
                    dl = run_colab(["download", remote_file, str(OUTPUTS_DIR / local_name)] + (["-s", session] if session else []), profile=profile, timeout=60)
                    if not dl.get("ok"):
                        update_job(job_id, ok=False, done=True, stage="Download failed", output=dl.get("output", "Download failed"))
                        return
                    record_output_owner(local_name, owner_id)
                    invalidate_outputs_cache()
                    update_job(job_id, ok=True, done=True, percent=100, stage=f"Done ({model_label})", url=f"/outputs/{local_name}", output=f"Generated with {model_label} on T4 ({profile})")
                except Exception as exc:
                    update_job(job_id, ok=False, done=True, stage="Image error", output=str(exc))
                finally:
                    finish_session_op(profile, session, owner_id)

            BG_EXECUTOR.submit(_run_img)
            self._send_json(202, {"ok": True, "job_id": job_id})
            return True

        if path in ("/api/media/audio", "/api/media/video"):
            is_audio = path == "/api/media/audio"
            prompt = str(data.get("prompt") or "").strip()[:4000]
            if not prompt:
                self._send_json(400, {"ok": False, "output": "Prompt is required"})
                return False
            if is_audio:
                m_key = str(data.get("audio_model") or "musicgen-small").strip()
                if m_key not in ALLOWED_AUDIO_MODELS:
                    self._send_json(400, {"ok": False, "output": f"Unsupported audio model: {m_key}"})
                    return False
                remote_file = "/tmp/colab_out.wav"
                ext = "wav"
            else:
                m_key = str(data.get("video_model") or "cogvideox-2b").strip()
                if m_key not in ALLOWED_VIDEO_MODELS:
                    self._send_json(400, {"ok": False, "output": f"Unsupported video model: {m_key}"})
                    return False
                remote_file = "/tmp/colab_out.mp4"
                ext = "mp4"
            job_id = create_job("media", owner_id, stage="Queued on Colab T4...", percent=5, meta={"type": "audio" if is_audio else "video", "model": m_key})

            def _run_av():
                try:
                    ensured = ensure_t4_session(profile=profile, session=session)
                    if not ensured.get("ok"):
                        update_job(job_id, ok=False, done=True, percent=100, stage="T4 session failed", output=ensured.get("output", ""))
                        return
                    update_job(job_id, percent=20, stage=f"Running {m_key} on T4...")
                    if is_audio:
                        if m_key == "kokoro-82m":
                            label = "Kokoro-82M (TTS)"
                            code = f"""
import numpy as np, subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "kokoro>=0.9.2", "soundfile"])
import soundfile as sf
from kokoro import KPipeline
pipe = KPipeline(lang_code="a")
chunks = [audio for _, _, audio in pipe({prompt!r}, voice="af_heart")]
sf.write({remote_file!r}, np.concatenate(chunks), 24000)
print("MEDIA_READY", flush=True)
"""
                        elif m_key == "stable-audio-open":
                            label = "Stable-Audio-Open-1.0"
                            code = f"""
import gc, subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "diffusers", "transformers", "accelerate", "soundfile", "torchsde"])
import torch, soundfile as sf
from diffusers import StableAudioPipeline
gc.collect(); torch.cuda.empty_cache()
pipe = StableAudioPipeline.from_pretrained("stabilityai/stable-audio-open-1.0", torch_dtype=torch.float16).to("cuda")
audio = pipe({prompt!r}, num_inference_steps=100, audio_end_in_s=10.0).audios[0]
sf.write({remote_file!r}, audio.T.float().cpu().numpy(), pipe.vae.sampling_rate)
del pipe; gc.collect(); torch.cuda.empty_cache()
print("MEDIA_READY", flush=True)
"""
                        else:
                            label = "MusicGen-Small"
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
                        timeout = 300
                    else:
                        if m_key == "cogvideox-2b":
                            label = "CogVideoX-2b"
                            code = f"""
import gc, shutil, subprocess, sys
print("STAGE:18:Checking Python packages & clearing VRAM...", flush=True)
import os
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
if shutil.which("ollama"):
    subprocess.run("ollama ps --format '{{{{.Name}}}}' 2>/dev/null | xargs -r -n1 ollama stop || true", shell=True)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "diffusers", "transformers", "accelerate", "imageio[ffmpeg]"])
import torch
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video
gc.collect(); torch.cuda.empty_cache()
pipe = CogVideoXPipeline.from_pretrained("THUDM/CogVideoX-2b", torch_dtype=torch.float16, low_cpu_mem_usage=True)
pipe.enable_model_cpu_offload()
pipe.vae.enable_tiling()
frames = pipe(prompt={prompt!r}, num_videos_per_prompt=1, num_inference_steps=30, num_frames=25, guidance_scale=6).frames[0]
export_to_video(frames, {remote_file!r}, fps=8)
del pipe; gc.collect(); torch.cuda.empty_cache()
print("MEDIA_READY", flush=True)
"""
                        else:
                            label = "Text-to-Video 1.7B"
                            code = f"""
import gc, subprocess, sys
try:
    import diffusers, imageio
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "diffusers", "transformers", "accelerate", "imageio[ffmpeg]"])
import torch
from diffusers import DiffusionPipeline
from diffusers.utils import export_to_video
pipe = DiffusionPipeline.from_pretrained("damo-vilab/text-to-video-ms-1.7b", torch_dtype=torch.float16, variant="fp16", low_cpu_mem_usage=True)
pipe.enable_model_cpu_offload()
frames = pipe({prompt!r}, num_inference_steps=20, num_frames=16).frames[0]
export_to_video(frames, {remote_file!r}, fps=8)
del pipe; gc.collect(); torch.cuda.empty_cache()
print("MEDIA_READY", flush=True)
"""
                        timeout = 420

                    ok_run, out_text = _run_streaming_colab_job(job_id, code, profile, session, timeout=timeout)
                    if not ok_run or "MEDIA_READY" not in out_text:
                        update_job(job_id, ok=False, done=True, stage="Generation failed", output=out_text or "Failed")
                        return
                    update_job(job_id, percent=92, stage=f"Downloading {ext.upper()} from Colab...")
                    local_name = f"{'audio' if is_audio else 'video'}_{uuid.uuid4().hex[:8]}.{ext}"
                    dl = run_colab(["download", remote_file, str(OUTPUTS_DIR / local_name)] + (["-s", session] if session else []), profile=profile, timeout=90)
                    if not dl.get("ok"):
                        update_job(job_id, ok=False, done=True, stage="Download failed", output=dl.get("output", "Download failed"))
                        return
                    record_output_owner(local_name, owner_id)
                    invalidate_outputs_cache()
                    update_job(job_id, ok=True, done=True, percent=100, stage=f"Done ({label})", url=f"/outputs/{local_name}", output=f"Generated with {label} on T4 ({profile})")
                except Exception as exc:
                    update_job(job_id, ok=False, done=True, stage="Media error", output=str(exc))
                finally:
                    finish_session_op(profile, session, owner_id)

            BG_EXECUTOR.submit(_run_av)
            self._send_json(202, {"ok": True, "job_id": job_id})
            return True

        if path == "/api/chat":
            message = str(data.get("message") or "").strip()[:16000]
            mode = str(data.get("mode") or "python")
            if not message:
                self._send_json(400, {"ok": False, "output": "Empty message"})
                return False
            log_json("info", "admin_exec", user_id=owner_id, mode=mode, profile=profile, request_id=self._req_id)
            if message.startswith("/") or mode == "cli":
                cmd_text = message.lstrip("/")
                if cmd_text.startswith("colab "):
                    cmd_text = cmd_text[len("colab "):]
                try:
                    parts = shlex.split(cmd_text)
                except ValueError as e:
                    self._send_json(400, {"ok": False, "output": f"Parse error: {e}"})
                    return False
                allowed_cmds = {"usage", "sessions", "new", "stop", "list", "ls"}
                if not parts or parts[0] not in allowed_cmds or any(p == "--config" or p.startswith("--config=") for p in parts):
                    self._send_json(403, {"ok": False, "output": f"CLI command not allowed. Allowed: {', '.join(sorted(allowed_cmds))}"})
                    return False
                self._send_json(200, run_colab(parts, profile=profile, timeout=90))
                return False
            if message.startswith("!") or mode == "shell":
                shell_cmd = message[1:].strip() if message.startswith("!") else message
                code = f"import subprocess\nr = subprocess.run({shell_cmd!r}, shell=True, text=True, capture_output=True)\nprint(r.stdout, end='')\nif r.stderr: print(r.stderr, end='')"
            else:
                code = message
            self._send_json(200, exec_python_on_colab(code, profile=profile, session=session, timeout=90))
            return False

        self._send_json(404, {"error": "Not found"})
        return False

    def log_message(self, format, *args):
        pass


class BoundedThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, server_address, handler_class, max_concurrency=MAX_CONCURRENT_REQUESTS):
        self._sem = threading.BoundedSemaphore(max_concurrency)
        super().__init__(server_address, handler_class)

    def process_request(self, request, client_address):
        if not self._sem.acquire(blocking=False):
            try:
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: 35\r\n\r\n{\"error\":\"Server busy, retry soon\"}")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        t = threading.Thread(target=self._process_with_release, args=(request, client_address), daemon=True)
        t.start()

    def _process_with_release(self, request, client_address):
        try:
            self.process_request_thread(request, client_address)
        finally:
            self._sem.release()


def main():
    if "--backup" in sys.argv:
        files = backup_dbs()
        print(json.dumps({"ok": True, "backups": files}))
        return

    server = BoundedThreadingHTTPServer((HOST, PORT), ColabChatHandler)

    def _shutdown(signum, _frame):
        log_json("info", "server_shutting_down", signal=signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _shutdown)
        except Exception:
            pass

    threading.Thread(target=_backup_daemon, daemon=True).start()
    log_json("info", "server_started", host=HOST, port=PORT, external_llm=bool(EXTERNAL_LLM_BASE_URL), bg_workers=MAX_BG_WORKERS, max_concurrency=MAX_CONCURRENT_REQUESTS)
    try:
        server.serve_forever()
    finally:
        BG_EXECUTOR.shutdown(wait=False)
        server.server_close()
        log_json("info", "server_stopped")


if __name__ == "__main__":
    main()
