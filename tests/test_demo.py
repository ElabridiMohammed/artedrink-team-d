"""Exercise the offline HTTP handler without opening a network port."""
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import demo


class Request:
    def __init__(self, path):
        self.request = f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:8000\r\n\r\n".encode()
        self.response = bytearray()

    def makefile(self, *args):
        return io.BytesIO(self.request)

    def sendall(self, data):
        self.response.extend(data)


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = SimpleNamespace(server_port=8000, files=demo.resources())

    def get(self, path):
        request = Request(path)
        with patch.object(demo.Dashboard, "log_message"):
            demo.Dashboard(request, ("127.0.0.1", 9000), self.server)
        return request.response.split(b"\r\n\r\n", 1)

    def test_routes(self):
        for path, (mime, expected) in self.server.files.items():
            with self.subTest(path=path):
                headers, body = self.get(path)
                self.assertIn(b"200 OK", headers)
                self.assertIn(mime.encode(), headers)
                self.assertEqual(body, expected)

    def test_results(self):
        lead = json.loads(self.get("/api/meta")[1])["lead_deal_id"]
        self.assertIn(lead, {d["id"] for d in json.loads(self.get("/api/deals")[1])})
        self.assertEqual(json.loads(self.get("/api/trust")[1])["test2"]["cases"], 4752)

    def test_private_files(self):
        for path in ("/../run.py", "/.git/config", "/results/lead.json"):
            self.assertIn(b"404", self.get(path)[0])
