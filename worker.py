#!/usr/bin/env python3
"""Pull-based Colab Swarm Worker: polls Coordinator Hub, runs tasks on local Ollama, posts results."""
import argparse
import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request


def http_json(url, data=None, token="", timeout=30):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Worker-Token"] = token
    body = json.dumps(data).encode("utf-8") if data is not None else None
    req = urllib.request.Request(url, data=body, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read(2 * 1024 * 1024).decode("utf-8"))


def run_ollama(ollama_url, model, prompt):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    res = http_json(f"{ollama_url.rstrip('/')}/api/chat", data=payload, timeout=180)
    return res.get("message", {}).get("content", "")


def main():
    parser = argparse.ArgumentParser(description="gpuuu Swarm Worker")
    parser.add_argument("--hub", default="http://localhost:8765", help="Coordinator Hub URL")
    parser.add_argument("--worker-id", default=f"{socket.gethostname()}-{os.getpid()}", help="Unique worker name")
    parser.add_argument("--token", default=os.environ.get("SWARM_TOKEN", ""), help="Optional worker token")
    parser.add_argument("--ollama", default="http://127.0.0.1:11434", help="Local Ollama URL")
    parser.add_argument("--interval", type=float, default=3.0, help="Poll interval in seconds")
    args = parser.parse_args()

    hub = args.hub.rstrip("/")
    print(f"[worker:{args.worker_id}] Polling {hub} (ollama={args.ollama})", flush=True)

    while True:
        try:
            q = urllib.parse.urlencode({"worker_id": args.worker_id})
            job = http_json(f"{hub}/api/swarm/next?{q}", token=args.token, timeout=15)
            task = job.get("task")
            if not task:
                time.sleep(args.interval)
                continue

            task_id = task["id"]
            model = task.get("model") or "qwen2.5-coder:14b"
            prompt = task["prompt"]
            print(f"[worker:{args.worker_id}] Claimed task #{task_id} ({model})", flush=True)

            try:
                reply = run_ollama(args.ollama, model, prompt)
                http_json(
                    f"{hub}/api/swarm/result",
                    data={"task_id": task_id, "worker_id": args.worker_id, "status": "done", "result": reply},
                    token=args.token,
                    timeout=20,
                )
                print(f"[worker:{args.worker_id}] Completed task #{task_id}", flush=True)
            except Exception as exc:
                try:
                    http_json(
                        f"{hub}/api/swarm/result",
                        data={"task_id": task_id, "worker_id": args.worker_id, "status": "failed", "result": str(exc)},
                        token=args.token,
                        timeout=20,
                    )
                except Exception as report_exc:
                    print(f"[worker:{args.worker_id}] Failed to report error for #{task_id}: {report_exc}", flush=True)
                print(f"[worker:{args.worker_id}] Failed task #{task_id}: {exc}", flush=True)

        except urllib.error.URLError as exc:
            print(f"[worker:{args.worker_id}] Hub unreachable: {exc}", flush=True)
            time.sleep(args.interval * 2)
        except Exception as exc:
            print(f"[worker:{args.worker_id}] Error: {exc}", flush=True)
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
