import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import email_filter as f
import gmail_orders as g


def part(mime, text, encoding="utf-8"):
    data = base64.urlsafe_b64encode(text.encode(encoding)).decode().rstrip("=")
    return {
        "mimeType": mime,
        "headers": [{"name": "Content-Type", "value": f"{mime}; charset={encoding}"}],
        "body": {"data": data},
    }


def message(mid, subject, body, headers=None):
    return {
        "id": mid,
        "threadId": f"thread-{mid}",
        "payload": {
            "headers": [
                {"name": "Date", "value": "Mon, 01 Dec 2026 10:00:00 +0000"},
                {"name": "From", "value": "Shop <shop@example.com>"},
                {"name": "Subject", "value": subject},
                *({"name": k, "value": v} for k, v in (headers or {}).items()),
            ],
            "parts": [part("text/plain", body)],
        },
    }


def record(subject, body="", headers=None):
    return f.MessageRecord(
        message_id="m",
        thread_id="t",
        date="",
        sender="Shop <shop@example.com>",
        subject=subject,
        body=body,
        headers=headers or {},
    )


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


class QueryTests(unittest.TestCase):
    def test_legacy_mode_is_unchanged(self):
        self.assertEqual(g.build_query("legacy"), g.QUERY + " -in:spam -in:trash")

    def test_scoped_mode_restricts_terms_to_subject(self):
        query = g.build_query("scoped")
        self.assertIn("subject:(", query)
        self.assertIn("-subject:(", query)
        self.assertIn("receipt", query)
        self.assertIn('"meet your expectations"', query)
        self.assertIn("-in:spam", query)
        self.assertNotIn("purchase", query)

    def test_union_mode_adds_body_wide_pass(self):
        scoped = g.build_query("scoped")
        union = g.build_query("union")
        self.assertNotEqual(scoped, union)
        self.assertIn(f"({g._subject_group(g.ORDER_TERMS)})", union)
        self.assertIn(" OR ", union)

    def test_date_bounds_and_promotions(self):
        query = g.build_query(
            "scoped",
            after="2026/01/01",
            before="2026/12/01",
            exclude_promotions=True,
        )
        self.assertIn("after:2026/01/01", query)
        self.assertIn("before:2026/12/01", query)
        self.assertIn("-category:promotions", query)

    def test_bad_date_is_rejected(self):
        with self.assertRaises(ValueError):
            g.build_query("scoped", after="2026-01-01")

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            g.build_query("everything")


class FilterTests(unittest.TestCase):
    def test_receipt_is_kept(self):
        decision = f.classify(
            record("Your receipt from Anthropic #1234-5678", "Total: $20.00")
        )
        self.assertEqual(decision.verdict, "keep")
        self.assertIn("order_subject", decision.reason_codes)
        self.assertIn("order_number_hash", decision.reason_codes)
        self.assertIn("total", decision.reason_codes)

    def test_dispatch_notice_is_kept(self):
        decision = f.classify(
            record(
                "Dispatched: 'The Green Mile [Blu-ray]'",
                "Your order #12345 has shipped. Total: EUR 12.99",
            )
        )
        self.assertEqual(decision.verdict, "keep")

    def test_review_and_feedback_requests_are_rejected(self):
        for subject in (
            "Leave feedback for the seller",
            "Boyan, did 'ASUS DVD Drive' meet your expectations? Review it",
        ):
            with self.subTest(subject=subject):
                decision = f.classify(record(subject, "Tell us what you think."))
                self.assertEqual(decision.verdict, "reject")
                self.assertIn("review_request", decision.reason_codes)

    def test_terms_and_subscription_updates_are_rejected(self):
        cases = (
            ("Important updates to our Terms of Service", "terms_update"),
            ("Your subscription access has been restored", "subscription_status"),
            ("Your Google Play refund has been approved", "refund_notice"),
            ("Complete checkout", "checkout_abandon"),
        )
        for subject, code in cases:
            with self.subTest(subject=subject):
                decision = f.classify(record(subject, "No action needed."))
                self.assertEqual(decision.verdict, "reject")
                self.assertIn(code, decision.reason_codes)

    def test_marketing_headers_are_negative(self):
        decision = f.classify(
            record(
                "A note from the shop",
                "Total: $10.00",
                {"list-unsubscribe": "<mailto:unsubscribe@example.com>"},
            )
        )
        self.assertEqual(decision.verdict, "review")
        self.assertIn("list_unsubscribe", decision.reason_codes)

    def test_uncertain_message_lands_in_review(self):
        decision = f.classify(record("Update from Shop", "Total: €10.00"))
        self.assertEqual(decision.verdict, "review")
        self.assertEqual(decision.score, 2)

    def test_empty_body_is_rejected(self):
        decision = f.classify(record("Hello", "(no readable body)"))
        self.assertEqual(decision.verdict, "reject")
        self.assertIn("no_body", decision.reason_codes)

    def test_marketing_delivery_subject_is_not_an_order(self):
        decision = f.classify(
            record(
                "A special delivery",
                "Your personal edit is ready. Total: BGN 93.89",
                {"list-unsubscribe": "<mailto:unsubscribe@example.com>"},
            )
        )
        self.assertEqual(decision.verdict, "review")
        self.assertIn("shipping_subject", decision.reason_codes)

    def test_post_purchase_rating_request_is_rejected(self):
        decision = f.classify(
            record(
                "Благодарим ти за поръчката от Ozone.bg! Оцени ни и ни помогни",
                "Поръчка #1026960728. Общо: 25.00 лв.",
            )
        )
        self.assertEqual(decision.verdict, "reject")
        self.assertIn("review_request", decision.reason_codes)

    def test_export_writes_audit_logs(self):
        service = MagicMock()
        messages = service.users().messages()
        messages.list().execute.return_value = {
            "messages": [{"id": "1"}, {"id": "2"}, {"id": "3"}]
        }
        messages.get().execute.side_effect = [
            message("1", "Your receipt #1234-5678", "Total: $20.00"),
            message("2", "Leave feedback for the seller", "Tell us more."),
            message("3", "Update from Shop", "Total: €10.00"),
        ]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            out = folder / "orders.txt"
            rejects = folder / "rejects.csv"
            review = folder / "review.csv"
            kept = g.export(
                service,
                10,
                out,
                filter_mode="on",
                rejects_path=rejects,
                review_path=review,
            )
            self.assertEqual(kept, 1)
            self.assertIn("Your receipt", out.read_text())
            self.assertNotIn("Leave feedback", out.read_text())
            self.assertNotIn("Update from Shop", out.read_text())
            reject_text = rejects.read_text(encoding="utf-8-sig")
            self.assertIn("Leave feedback for the seller", reject_text)
            self.assertIn("review_request", reject_text)
            review_text = review.read_text(encoding="utf-8-sig")
            self.assertIn("Update from Shop", review_text)
            self.assertIn("score", review_text)


if __name__ == "__main__":
    unittest.main()
