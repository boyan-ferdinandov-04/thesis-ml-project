"""Offline checks with a fake Gmail service: python -m unittest"""

import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import gmail_orders as g


def part(mime, text, encoding="utf-8"):
    data = base64.urlsafe_b64encode(text.encode(encoding)).decode().rstrip("=")
    return {
        "mimeType": mime,
        "headers": [{"name": "Content-Type", "value": f"{mime}; charset={encoding}"}],
        "body": {"data": data},
    }


class Tests(unittest.TestCase):
    def test_html_cleaning(self):
        text = g.html_to_text(
            "<html><head><title>T</title><style>p{}</style></head><body><!-- c -->"
            "<div style='display: none'>preheader<span style='display:none'>x</span></div>"
            "<script>bad()</script><p>Total:\n <b>$5</b> &amp;&nbsp;tax</p><br><br><br>"
            "<table><tr><td>Item</td><td>1</td></tr></table></body></html>"
        )
        self.assertEqual(text, "Total: $5 & tax\n\nItem 1")

    def test_unclosed_head_keeps_body(self):
        self.assertEqual(
            g.html_to_text("<head><style>a{}</style><body><p>kept</p>"), "kept"
        )

    def test_prefers_plain_then_falls_back(self):
        html_part = part("text/html", "<p>from html</p>")
        both = {"parts": [part("text/plain", "from plain"), html_part]}
        self.assertEqual(g.extract_body(both, None, "id"), "from plain")
        broken = {"mimeType": "text/plain", "body": {"data": "!!not base64!!"}}
        self.assertEqual(
            g.extract_body({"parts": [broken, html_part]}, None, "id"), "from html"
        )
        self.assertEqual(g.extract_body({}, None, "id"), "")

    def test_charset_and_attachment_body(self):
        latin = part("text/plain", "café", "iso-8859-1")
        self.assertEqual(g.extract_body(latin, None, "id"), "café")
        service = MagicMock()
        attachments = service.users().messages().attachments()
        attachments.get().execute.return_value = {
            "data": part("text/plain", "big")["body"]["data"]
        }
        stored = {"mimeType": "text/plain", "body": {"attachmentId": "a"}}
        self.assertEqual(g.extract_body(stored, service, "id"), "big")

    def test_pagination_limit_and_skipping_failures(self):
        service = MagicMock()
        messages = service.users().messages()
        messages.list().execute.side_effect = [
            {"messages": [{"id": "1"}], "nextPageToken": "next"},
            {"messages": [{"id": "2"}, {"id": "3"}], "nextPageToken": "more"},
        ]
        ok = {"id": "1", "payload": part("text/plain", "hello")}
        messages.get().execute.side_effect = [ok, OSError("429"), ok]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "out.txt"
            self.assertEqual(g.export(service, 3, out), 2)
            self.assertEqual(out.read_text().count("hello"), 2)
            self.assertIn("SUBJECT: (unknown)", out.read_text())
            messages.list().execute.side_effect = [{}]
            self.assertEqual(g.export(service, 3, out), 0)
            self.assertIn("hello", out.read_text())


if __name__ == "__main__":
    unittest.main()
