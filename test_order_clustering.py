import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent / "clustering"))

import order_clustering as oc

LINE = "=" * 50


def record(date, sender, subject, body):
    return (
        f"{LINE}\nDATE: {date}\nFROM: {sender}\nSUBJECT: {subject}\n"
        f"{'-' * 50}\n{body}\n{LINE}\n"
    )


class Tests(unittest.TestCase):
    def test_split_parses_headers_and_drops_empty_records(self):
        blocks = [
            record(
                "Mon, 01 Dec 2026 10:00:00 +0000",
                '"Shop" <orders@shop.example>',
                "Your order #123",
                "One blue widget. Total 10 EUR. https://shop.example/track/abc",
            ),
            "",
            record(
                "Tue, 02 Dec 2026 11:00:00 +0000",
                "Tickets <no-reply@tickets.example>",
                "Your ticket",
                "Departure Sofia 08:00, seat 12A.",
            ),
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "orders.txt"
            path.write_text("\n".join(blocks), encoding="utf-8")
            emails = oc.load_emails(path)

        self.assertEqual(len(emails), 2)
        self.assertEqual([e.index for e in emails], [1, 2])
        self.assertEqual(emails[0].sender, '"Shop" <orders@shop.example>')
        self.assertEqual(emails[0].subject, "Your order #123")
        self.assertTrue(emails[0].body.startswith("One blue widget."))
        self.assertNotIn("DATE:", emails[0].body)
        self.assertNotIn("SUBJECT:", emails[1].body)

    def test_text_views_and_url_stripping(self):
        email = oc.Email(
            index=1,
            date="d",
            sender="s",
            subject="subj",
            body="Body text https://example.com/very/long/token",
            raw="DATE: d\nFROM: s\nSUBJECT: subj\n---\nBody text https://example.com/x",
        )
        self.assertIn("DATE:", oc.text_view(email, "full", strip_urls=False))
        self.assertNotIn("DATE:", oc.text_view(email, "body", strip_urls=False))
        cleaned = oc.text_view(email, "body", strip_urls=True)
        self.assertNotIn("http", cleaned)
        self.assertIn("Body text", cleaned)

    def test_snippet_collapses_whitespace_and_truncates(self):
        text = "word " * 100
        result = oc.snippet(text, 40)
        self.assertLessEqual(len(result), 43)
        self.assertTrue(result.endswith("..."))
        self.assertEqual(oc.snippet("a\n\n b\tc", 100), "a b c")

    def test_cluster_csv_is_sorted_and_complete(self):
        emails = [
            oc.Email(i, "d", f"Sender {i}", f"Subject {i}", f"Body {i}", f"raw {i}")
            for i in range(1, 5)
        ]
        model = SimpleNamespace(labels_=[1, 0, 1, 0])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clusters.csv"
            oc.write_cluster_csv(path, emails, model, 100)
            with path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(len(rows), 4)
        self.assertEqual([int(r["cluster"]) for r in rows], [0, 0, 1, 1])
        self.assertEqual([int(r["email_id"]) for r in rows], [2, 4, 1, 3])
        self.assertEqual(
            list(rows[0]),
            ["email_id", "cluster", "date", "from", "subject", "n_chars", "snippet"],
        )


if __name__ == "__main__":
    unittest.main()
