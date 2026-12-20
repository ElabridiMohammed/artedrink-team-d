"""Serve the competition dashboard from the bundled results with standard Python."""
import json
import mimetypes
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from src.api import server


def resources():
    """Only expose the compiled interface and the dashboard's public endpoints."""
    files = {}
    for path in server.DIST.rglob("*"):
        if path.is_file() and not path.is_symlink():
            mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            files["/" + path.relative_to(server.DIST).as_posix()] = mime, path.read_bytes()
    files["/"] = files["/index.html"]

    data = {"meta": server.meta(), "deals": server.deals(), "trust": server.trust()}
    for kind in ("timeline", "bar"):
        for path in (server.EFFECTS / kind).glob("*.json"):
            data[f"{kind}/{path.stem}"] = server.load(path)
    for name, value in data.items():
        files["/api/" + name] = "application/json", json.dumps(value, allow_nan=False).encode()
    return files


class Dashboard(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            return self.send_error(400)
        resource = self.server.files.get(urlsplit(self.path).path)
        if resource is None:
            return self.send_error(404)
        mime, content = resource
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), Dashboard) as http:
        http.files = resources()
        url = f"http://127.0.0.1:{http.server_port}/"
        print(f"Open {url} in your browser. Press Ctrl+C to stop.", flush=True)
        webbrowser.open(url)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
