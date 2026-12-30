import gzip
import http.client
import importlib
import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class GpuuuServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(prefix="gpuuu_test_")
        os.environ["GPUUU_DATA_DIR"] = cls.tmpdir.name
        os.environ["GPUUU_HOST"] = "127.0.0.1"
        os.environ["GPUUU_SECRET_KEY"] = "unit-test-secret-key-not-for-prod"
        os.environ["GPUUU_DISABLE_REGISTER"] = "1"
        os.environ["SWARM_TOKEN"] = "test-swarm-tok"
        os.environ.pop("GPUUU_API_KEY", None)
        os.environ.pop("GPUUU_ADMIN_PASS", None)
        import server as srv
        cls.srv = importlib.reload(srv)
        cls.httpd = cls.srv.BoundedThreadingHTTPServer(("127.0.0.1", 0), cls.srv.ColabChatHandler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.srv.BG_EXECUTOR.shutdown(wait=False)
        cls.tmpdir.cleanup()

    def _req(self, method, path, body=None, headers=None, raw_body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        hdrs = dict(headers or {})
        payload = raw_body
        if payload is None and body is not None:
            payload = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = dict((k.lower(), v) for k, v in resp.getheaders())
        conn.close()
        return resp.status, resp_headers, data

    def _cookie_from(self, headers):
        sc = headers.get("set-cookie", "")
        return sc.split(";", 1)[0] if sc else ""

    def _login(self, username, password):
        st, hdrs, data = self._req("POST", "/api/auth/login", body={"username": username, "password": password})
        self.assertEqual(st, 200, f"Login failed for {username}: {data}")
        return self._cookie_from(hdrs), json.loads(data)["csrf_token"]

    def test_01_health_and_security_headers(self):
        st, hdrs, data = self._req("GET", "/healthz")
        self.assertEqual(st, 200)
        self.assertTrue(json.loads(data)["ok"])
        self.assertEqual(hdrs.get("x-content-type-options"), "nosniff")
        self.assertEqual(hdrs.get("x-frame-options"), "DENY")
        self.assertTrue(hdrs.get("content-security-policy"))
        self.assertTrue(hdrs.get("x-request-id"))

        st_me, hdrs_me, _ = self._req("GET", "/api/auth/me")
        self.assertEqual(st_me, 200)
        self.assertEqual(hdrs_me.get("cache-control"), "no-store")

        st2, _, data2 = self._req("GET", "/readyz")
        self.assertEqual(st2, 200)
        self.assertTrue(json.loads(data2)["ok"])

    def test_02_fail_closed_auth_and_machine_tokens(self):
        for method, path in (
            ("GET", "/api/conversations"),
            ("GET", "/api/profiles"),
            ("GET", "/api/outputs"),
            ("GET", "/api/admin/users"),
            ("POST", "/api/chat"),
            ("POST", "/api/action"),
            ("POST", "/api/profiles/delete"),
        ):
            st, _, _ = self._req(method, path, body={} if method == "POST" else None)
            self.assertEqual(st, 401, f"Expected 401 for {method} {path}")

        st, _, _ = self._req("GET", "/v1/models")
        self.assertEqual(st, 503)
        st, _, _ = self._req("POST", "/v1/chat/completions", body={"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(st, 503)
        st, _, _ = self._req("GET", "/api/swarm/next?worker_id=w1")
        self.assertEqual(st, 401)
        st, _, _ = self._req("POST", "/api/swarm/result", body={"task_id": 1})
        self.assertEqual(st, 401)

    def test_03_bootstrap_invite_only_rbac_csrf_and_isolation(self):
        # Seed a legacy unowned conversation to verify bootstrap claims it privately
        with self.srv.db_conn(self.srv.CHAT_DB) as conn:
            conn.execute("INSERT INTO conversations (id, title, owner_id, updated_at) VALUES ('legacy1', 'Legacy Private', '', ?)", (time.time(),))

        # First user becomes admin
        st, hdrs, data = self._req("POST", "/api/auth/register", body={"username": "boss", "password": "strongpassword1"})
        self.assertEqual(st, 201)
        sc = hdrs.get("set-cookie", "")
        self.assertIn("HttpOnly", sc)
        self.assertIn("SameSite=Lax", sc)
        admin_cookie = self._cookie_from(hdrs)
        admin_csrf = json.loads(data)["csrf_token"]

        # Public registration blocked by default after bootstrap
        st, _, _ = self._req("POST", "/api/auth/register", body={"username": "stranger", "password": "strongpassword9"})
        self.assertEqual(st, 403)

        # Admin creates viewer1 and editor alice
        st, _, _ = self._req(
            "POST", "/api/admin/users",
            body={"action": "create", "username": "viewer1", "password": "strongpassword2", "role": "viewer"},
            headers={"Cookie": admin_cookie, "X-CSRF-Token": admin_csrf},
        )
        self.assertEqual(st, 201)
        st, _, d_alice = self._req(
            "POST", "/api/admin/users",
            body={"action": "create", "username": "alice", "password": "strongpassword3", "role": "editor"},
            headers={"Cookie": admin_cookie, "X-CSRF-Token": admin_csrf},
        )
        self.assertEqual(st, 201)
        alice_id = json.loads(d_alice)["user"]["id"]

        viewer_cookie, viewer_csrf = self._login("viewer1", "strongpassword2")
        alice_cookie, alice_csrf = self._login("alice", "strongpassword3")

        # Export-key disabled even for admin
        st, _, _ = self._req("GET", "/api/profiles/export-key?profile=default", headers={"Cookie": admin_cookie})
        self.assertEqual(st, 403)

        # Missing CSRF & bad Origin rejected (including logout)
        st, _, _ = self._req("POST", "/api/save-file", body={"filename": "a.txt", "content": "x"}, headers={"Cookie": admin_cookie})
        self.assertEqual(st, 403)
        st, _, _ = self._req("POST", "/api/auth/logout", headers={"Cookie": admin_cookie})
        self.assertEqual(st, 403)
        st, _, _ = self._req(
            "POST", "/api/save-file", body={"filename": "a.txt", "content": "x"},
            headers={"Cookie": admin_cookie, "X-CSRF-Token": admin_csrf, "Origin": "https://evil.example"},
        )
        self.assertEqual(st, 403)

        # Viewer denied admin & editor mutating routes and legacy chats
        st, _, _ = self._req("POST", "/api/action", body={"action": "sessions"}, headers={"Cookie": viewer_cookie, "X-CSRF-Token": viewer_csrf})
        self.assertEqual(st, 403)
        st, _, _ = self._req("POST", "/api/save-file", body={"filename": "a.txt", "content": "x"}, headers={"Cookie": viewer_cookie, "X-CSRF-Token": viewer_csrf})
        self.assertEqual(st, 403)
        st, _, _ = self._req("GET", "/api/conversations/get?id=legacy1", headers={"Cookie": viewer_cookie})
        self.assertEqual(st, 404)

        # Admin saves files -> collision safe, HTML as attachment, viewer CANNOT see or download admin's file
        st, _, d1 = self._req("POST", "/api/save-file", body={"filename": "demo.html", "content": "<h1>1</h1>"}, headers={"Cookie": admin_cookie, "X-CSRF-Token": admin_csrf})
        st, _, d2 = self._req("POST", "/api/save-file", body={"filename": "demo.html", "content": "<h1>2</h1>"}, headers={"Cookie": admin_cookie, "X-CSRF-Token": admin_csrf})
        f1, f2 = json.loads(d1)["filename"], json.loads(d2)["filename"]
        self.assertNotEqual(f1, f2)
        st, oh, _ = self._req("GET", f"/outputs/{f1}", headers={"Cookie": admin_cookie})
        self.assertEqual(st, 200)
        self.assertIn("attachment", oh.get("content-disposition", ""))
        self.assertEqual(oh.get("x-content-type-options"), "nosniff")
        st, _, v_out = self._req("GET", "/api/outputs", headers={"Cookie": viewer_cookie})
        self.assertEqual(json.loads(v_out)["total"], 0)
        st, _, _ = self._req("GET", f"/outputs/{f1}", headers={"Cookie": viewer_cookie})
        self.assertEqual(st, 404)

        # Consent-based profile pool isolation
        self.srv.save_profile_key("aliceprof", '{"token":"alice-private-tok"}')
        self.srv.register_profile_meta("aliceprof", alice_id, shared_pool=False)
        # Alice cannot access default admin profile
        st, _, _ = self._req("GET", "/api/status?profile=default", headers={"Cookie": alice_cookie})
        self.assertEqual(st, 403)
        # Admin cannot use Alice's private profile before consent
        st, _, _ = self._req("GET", "/api/status?profile=aliceprof", headers={"Cookie": admin_cookie})
        self.assertEqual(st, 403)
        # Alice opts into shared pool
        st, _, _ = self._req(
            "POST", "/api/profiles/share",
            body={"profile": "aliceprof", "shared_pool": True},
            headers={"Cookie": alice_cookie, "X-CSRF-Token": alice_csrf},
        )
        self.assertEqual(st, 200)
        st, _, pdata = self._req("GET", "/api/profiles", headers={"Cookie": admin_cookie})
        self.assertEqual(st, 200)
        self.assertNotIn("alice-private-tok", pdata.decode("utf-8"))
        self.assertIn("aliceprof", [a["name"] for a in json.loads(pdata)["accounts"] if not a["private_to_owner"]])

        # Drive token lookup never falls back silently to default profile
        tok, err = self.srv.get_drive_access_token("missingprof")
        self.assertIsNone(tok)
        self.assertTrue(err)

        # Revoking alice sessions kills her cookie
        st, _, _ = self._req(
            "POST", "/api/admin/users",
            body={"action": "revoke", "user_id": alice_id},
            headers={"Cookie": admin_cookie, "X-CSRF-Token": admin_csrf},
        )
        self.assertEqual(st, 200)
        st, _, _ = self._req("GET", "/api/profiles", headers={"Cookie": alice_cookie})
        self.assertEqual(st, 401)

        # Admin CLI /api/chat blocks download & --config host overwrites
        st, _, _ = self._req(
            "POST", "/api/chat",
            body={"message": "/colab download /tmp/evil /app/server.py", "mode": "cli"},
            headers={"Cookie": admin_cookie, "X-CSRF-Token": admin_csrf},
        )
        self.assertEqual(st, 403)
        st, _, _ = self._req(
            "POST", "/api/chat",
            body={"message": "/colab usage --config /tmp/x", "mode": "cli"},
            headers={"Cookie": admin_cookie, "X-CSRF-Token": admin_csrf},
        )
        self.assertEqual(st, 403)

        # Swarm lease ownership race check
        st, _, disp = self._req(
            "POST", "/api/swarm/dispatch",
            body={"goal": "hello"},
            headers={"Cookie": admin_cookie, "X-CSRF-Token": admin_csrf},
        )
        tid = json.loads(disp)["created_ids"][0]
        self._req("GET", "/api/swarm/next?worker_id=w1", headers={"X-Worker-Token": "test-swarm-tok"})
        st_stale, _, _ = self._req(
            "POST", "/api/swarm/result",
            body={"task_id": tid, "worker_id": "w_wrong", "status": "done", "result": "hijack"},
            headers={"X-Worker-Token": "test-swarm-tok"},
        )
        self.assertEqual(st_stale, 409)
        st_ok, _, _ = self._req(
            "POST", "/api/swarm/result",
            body={"task_id": tid, "worker_id": "w1", "status": "done", "result": "legit"},
            headers={"X-Worker-Token": "test-swarm-tok"},
        )
        self.assertEqual(st_ok, 200)

        # Logout with CSRF invalidates session
        st, _, _ = self._req("POST", "/api/auth/logout", headers={"Cookie": admin_cookie, "X-CSRF-Token": admin_csrf})
        self.assertEqual(st, 200)
        st, _, _ = self._req("GET", "/api/profiles", headers={"Cookie": admin_cookie})
        self.assertEqual(st, 401)

    def test_04_login_uniform_error_limits_chunked_and_rate_limit(self):
        # Reset limiter so prior test logins don't interfere
        self.srv.RATE_LIMITER._buckets.clear()
        st1, _, d1 = self._req("POST", "/api/auth/login", body={"username": "no_such_user", "password": "bad"})
        st2, _, d2 = self._req("POST", "/api/auth/login", body={"username": "boss", "password": "bad"})
        self.assertEqual(st1, 401)
        self.assertEqual(st2, 401)
        self.assertEqual(json.loads(d1)["output"], json.loads(d2)["output"])

        # Auth body > 8KB rejected with 413
        st, _, _ = self._req("POST", "/api/auth/login", raw_body=b"{}", headers={"Content-Length": "9000"})
        self.assertEqual(st, 413)

        # Password > 256 chars rejected cleanly
        st, _, _ = self._req("POST", "/api/auth/login", body={"username": "boss", "password": "x" * 300})
        self.assertEqual(st, 400)

        # Chunked transfer rejected
        st, _, _ = self._req("POST", "/api/auth/login", raw_body=b"0\r\n\r\n", headers={"Transfer-Encoding": "chunked"})
        self.assertEqual(st, 411)

        # Rate limit trips on auth bucket (10/60s)
        saw_429 = False
        for _ in range(12):
            st, hdrs, _ = self._req("POST", "/api/auth/login", body={"username": "boss", "password": "bad"})
            if st == 429:
                saw_429 = True
                self.assertTrue(hdrs.get("retry-after"))
                break
        self.assertTrue(saw_429)

    def test_05_gzip_compression(self):
        st, hdrs, data = self._req("GET", "/", headers={"Accept-Encoding": "gzip"})
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("content-encoding"), "gzip")
        self.assertIn("Colab T4 Studio", gzip.decompress(data).decode("utf-8"))

    def test_06_ssrf_encryption_wal_backup_locks_breaker_and_dashes(self):
        self.assertEqual(self.srv.safe_profile("--config"), "config")
        self.assertEqual(self.srv.safe_session("--help"), "help")

        for bad in (
            "127.0.0.1", "10.0.0.1", "172.16.0.1", "192.168.1.1", "169.254.169.254",
            "100.64.0.1", "::1", "::ffff:127.0.0.1", "64:ff9b::127.0.0.1", "2001::1", "2002:7f00:1::",
        ):
            self.assertTrue(self.srv._is_blocked_ip(bad), f"Should block {bad}")
        self.assertFalse(self.srv._is_blocked_ip("1.1.1.1"))
        with self.assertRaises(ValueError):
            self.srv._safe_http_get(f"http://127.0.0.1:{self.port}/healthz")
        with self.assertRaises(ValueError):
            self.srv._safe_http_get("http://example.com:8080/")
        with self.assertRaises(ValueError):
            self.srv._safe_http_get("file:///etc/passwd")

        raw_tok = '{"token":"super-secret-oauth-token"}'
        self.srv.save_profile_key("encprof", raw_tok)
        disk_txt = (self.srv.profile_dir("encprof") / "saved_key.txt").read_text(encoding="utf-8")
        self.assertTrue(disk_txt.startswith("enc:v1:"))
        self.assertNotIn("super-secret-oauth-token", disk_txt)
        self.assertEqual(self.srv.get_profile_key("encprof"), raw_tok)

        with self.srv.db_conn(self.srv.CHAT_DB) as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        self.assertEqual(mode.lower(), "wal")

        backups = self.srv.backup_dbs()
        chat_backup = next(b for b in backups if "chats_" in b)
        restored = Path(self.tmpdir.name) / "restored_chats.db"
        self.srv.restore_db(chat_backup, restored)
        rc = sqlite3.connect(str(restored))
        try:
            cnt = rc.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        finally:
            rc.close()
        self.assertGreaterEqual(cnt, 3)

        # Single-flight half-open CircuitBreaker
        cb = self.srv.CircuitBreaker(failure_threshold=2, cooldown_s=0.05)
        cb.record_failure()
        cb.record_failure()
        self.assertFalse(cb.allow())
        time.sleep(0.08)
        self.assertTrue(cb.allow())   # single probe allowed
        self.assertFalse(cb.allow())  # second concurrent caller blocked while probing
        cb.record_success()
        self.assertTrue(cb.allow())

        # ensure_t4_session never calls `stop --all`
        calls = []
        def fake_run_colab(args, profile="default", timeout=60):
            calls.append(args)
            if args == ["sessions"]:
                return {"ok": True, "output": "No active sessions."}
            return {"ok": False, "code": 1, "output": "Allocation refused (precondition failed)."}

        with mock.patch.object(self.srv, "run_colab", side_effect=fake_run_colab):
            res = self.srv.ensure_t4_session("default")
        self.assertFalse(res["ok"])
        self.assertEqual(res["code"], 503)
        self.assertNotIn(["stop", "--all"], calls)


if __name__ == "__main__":
    unittest.main(verbosity=2)
