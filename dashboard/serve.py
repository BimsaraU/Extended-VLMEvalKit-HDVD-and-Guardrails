"""Serve the guardbench dashboard locally and rebuild it whenever new runs appear.

    python dashboard/serve.py [--results outputs] [--port 8765] [--open]

Binds to 127.0.0.1 only. Each page load checks the work dir; if any metrics file changed, the page is rebuilt first,
so a browser refresh after a run shows it. Standard library + PyYAML only.
"""
from __future__ import annotations

import argparse
import http.server
import sys
import threading
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import build_dashboard  # noqa: E402


def fingerprint(results: Path):
    if not results.is_dir():
        return ()
    return tuple(sorted((str(p), p.stat().st_mtime_ns) for p in results.rglob("*_metrics.json") if p.is_file()))


def make_handler(results: Path, out: Path):
    state = {"fp": None}
    lock = threading.Lock()

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(out.parent), **kw)

        def do_GET(self):
            if self.path.split("?")[0] in ("/", "/index.html"):
                with lock:
                    fp = fingerprint(results)
                    if fp != state["fp"] or not out.exists():
                        build_dashboard(results, out)
                        state["fp"] = fp
                self.path = "/index.html"
            return super().do_GET()

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Serve the guardbench dashboard")
    ap.add_argument("--results", default="outputs", help="VLMEvalKit work dir (run.py --work-dir / $GUARD_WORK_DIR)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "build" / "index.html"))
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    a = ap.parse_args(argv)
    results, out = Path(a.results).resolve(), Path(a.out).resolve()
    build_dashboard(results, out)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(results, out))
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"Guardbench dashboard: {url}  (results: {results})  Ctrl+C to stop", flush=True)
    if a.open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
