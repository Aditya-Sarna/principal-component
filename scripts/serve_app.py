#!/usr/bin/env python3
"""Static host for the public app (explorer + compare). No chat backend."""
from __future__ import annotations

import http.server
import socketserver
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "app"
PORT = 8080


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)


def main() -> None:
    with socketserver.TCPServer(("", PORT), Handler) as httpd:
        print(f"Serving {ROOT} at http://127.0.0.1:{PORT}/")
        print("  explorer:  /index.html")
        print("  compare:   /compare.html")
        print("  paper:     /downloads/principal_component.pdf")
        print("  slides:    /downloads/principal_component_slides.pdf")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
