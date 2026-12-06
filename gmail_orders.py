import argparse
import base64
import csv
import html
import os
import re
import sys
import tempfile
from collections import Counter
from email.message import Message
from pathlib import Path

import httplib2
from bs4 import BeautifulSoup, NavigableString
from google.auth.exceptions import GoogleAuthError, RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from email_filter import Decision, MessageRecord, classify

SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
QUERY = (
    '("order confirmation" OR "thank you for your order" OR "receipt" OR "invoice" '
    'OR "purchase" OR "your order has been") -category:promotions'
)
MAX_RESULTS = 50

ORDER_TERMS = (
    '"order confirmation"',
    '"order confirmed"',
    '"thank you for your order"',
    '"your order"',
    "receipt",
    "invoice",
    "confirmation",
    "dispatched",
    "shipped",
    "shipment",
    "delivery",
    "ticket",
    "bestellbestätigung",
    "bestellung",
    "rechnung",
    "quittung",
    "versand",
    "versandbestätigung",
    "lieferung",
    "фактура",
    "поръчка",
    "квитанция",
    '"касова бележка"',
    "билет",
)
NEGATIVE_TERMS = (
    '"terms of service"',
    '"privacy policy"',
    '"t&cs"',
    "terms",
    "review",
    "feedback",
    '"meet your expectations"',
    "newsletter",
    '"complete checkout"',
    '"subscription access"',
)

BODY_TERMS = (
    '"order confirmation"',
    '"order confirmed"',
    '"thank you for your order"',
    '"your order"',
    "receipt",
    "invoice",
    "bestellbestätigung",
    "rechnung",
    "quittung",
    "фактура",
    "поръчка",
    "квитанция",
    '"касова бележка"',
)
QUERY_MODES = ("legacy", "scoped", "union")
DATE_BOUND = re.compile(r"^\d{4}/\d{2}/\d{2}$")
RETRIES = 5  
HERE = Path(__file__).resolve().parent
API_ERRORS = (HttpError, httplib2.HttpLib2Error, OSError)

BLOCK_TAGS = [
    "address",
    "article",
    "aside",
    "blockquote",
    "br",
    "caption",
    "center",
    "dd",
    "div",
    "dl",
    "dt",
    "footer",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "hr",
    "li",
    "main",
    "nav",
    "ol",
    "p",
    "pre",
    "section",
    "table",
    "tr",
    "ul",
]
HIDDEN_STYLE = re.compile(
    r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)", re.I
)
INVISIBLE_CHARS = re.compile("[­͏​-‏⁠﻿]")


def _subject_group(terms):
    return "subject:(" + " OR ".join(terms) + ")"


def build_query(
    mode="union", after=None, before=None, exclude_promotions=False
):
    """Build the Gmail search string for candidate generation.

    ``legacy`` keeps the original query for before/after comparisons.
    ``scoped`` restricts order terms to the subject and adds negative subject
    terms.``email_filter.classify`` then removes the non-orders.
    """
    if mode not in QUERY_MODES:
        raise ValueError(f"unknown query mode: {mode}")
    if after and not DATE_BOUND.match(after):
        raise ValueError("after must look like YYYY/MM/DD")
    if before and not DATE_BOUND.match(before):
        raise ValueError("before must look like YYYY/MM/DD")

    if mode == "legacy":
        parts = [QUERY]
    else:
        parts = [_subject_group(ORDER_TERMS)]
        parts.append("-subject:(" + " OR ".join(NEGATIVE_TERMS) + ")")
        if mode == "union":
            parts[0] = (
                f"(({parts[0]}) OR ({' OR '.join(BODY_TERMS)}))"
            )

    parts.extend(["-in:spam", "-in:trash"])
    if exclude_promotions:
        parts.append("-category:promotions")
    if after:
        parts.append(f"after:{after}")
    if before:
        parts.append(f"before:{before}")
    return " ".join(parts)


def get_service():
    token = HERE / "token.json"
    creds = None
    if token.exists():
        try:
            creds = Credentials.from_authorized_user_file(token, SCOPES)
        except ValueError:
            print("token.json is unreadable, signing in again.", file=sys.stderr)
    if creds and not creds.valid and creds.refresh_token:
        try:
            creds.refresh(Request())
        except RefreshError:  # revoked or expired (7 days for apps in "Testing")
            creds = None
    if not creds or not creds.valid:
        secrets = HERE / "credentials.json"
        if not secrets.exists():
            sys.exit(
                f"Missing {secrets}. Download an OAuth 'Desktop app' client from Google Cloud."
            )
        creds = InstalledAppFlow.from_client_secrets_file(
            secrets, SCOPES
        ).run_local_server(port=0)
    with open(os.open(token, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        f.write(creds.to_json())
    return build("gmail", "v1", credentials=creds)


def clean_text(text):
    text = INVISIBLE_CHARS.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = re.sub(r"[^\S\n]+", " ", text)  # includes non-breaking spaces
    text = "\n".join(line.strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def html_to_text(markup):
    soup = BeautifulSoup(markup, "lxml")
    for tag in soup(["script", "style", "head", "title", "noscript", "template"]):
        tag.decompose()
    for tag in soup.find_all(True):
        if not tag.decomposed and (
            tag.has_attr("hidden") or HIDDEN_STYLE.search(tag.get("style", ""))
        ):
            tag.decompose()
    for node in soup.find_all(string=True):
        if type(node) is NavigableString and not node.find_parent("pre"):
            node.replace_with(re.sub(r"\s+", " ", node))
    for tag in soup.find_all(["td", "th"]):
        tag.insert_after(" ")
    for tag in soup.find_all(BLOCK_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n")
    return clean_text(soup.get_text())


def decode_part(part, service, message_id):
    body = part.get("body", {})
    data = body.get("data")
    try:
        if not data and body.get("attachmentId"):
            data = (
                service.users()
                .messages()
                .attachments()
                .get(userId="me", messageId=message_id, id=body["attachmentId"])
                .execute(num_retries=RETRIES)
                .get("data")
            )
        if not data:
            return ""
        raw = base64.b64decode(
            data + "=" * (-len(data) % 4), altchars=b"-_", validate=True
        )
    except (ValueError, *API_ERRORS) as e:
        print(f"  {message_id}: skipped a body part ({e})", file=sys.stderr)
        return ""
    header = Message()
    for h in part.get("headers", []):
        if h["name"].lower() == "content-type":
            header["Content-Type"] = h["value"]
    for charset in ("utf-8", header.get_content_charset()):
        try:
            if charset:
                return raw.decode(charset)
        except (UnicodeDecodeError, LookupError):
            pass
    return raw.decode("utf-8", errors="replace")


def walk(part):
    yield part
    for child in part.get("parts", []):
        yield from walk(child)


def extract_body(payload, service, message_id):
    parts = [p for p in walk(payload) if not p.get("filename")]  # filename = attachment
    for mime in ("text/plain", "text/html"):
        texts = []
        for part in parts:
            if part.get("mimeType", "").lower() != mime:
                continue
            raw = decode_part(part, service, message_id)
            is_html = mime == "text/html" or raw.lstrip().lower().startswith(
                ("<!doctype", "<html")
            )
            texts.append(
                html_to_text(raw) if is_html else clean_text(html.unescape(raw))
            )
        body = "\n\n".join(t for t in texts if t)
        if body:
            return body
    return ""


def search(service, max_results, query=QUERY):
    ids, page_token = [], None
    seen = set()
    while len(ids) < max_results:
        try:
            page = (
                service.users()
                .messages()
                .list(
                    userId="me",
                    q=query,
                    pageToken=page_token,
                    maxResults=min(500, max_results - len(ids)),
                )
                .execute(num_retries=RETRIES)
            )
        except API_ERRORS as e:
            if not ids:
                raise
            print(
                f"Search stopped early, keeping {len(ids)} results ({e})",
                file=sys.stderr,
            )
            break
        for message in page.get("messages", []):
            if message["id"] not in seen:
                seen.add(message["id"])
                ids.append(message["id"])
        page_token = page.get("nextPageToken")
        if not page_token:
            break
    return ids[:max_results]


def build_record(message, service):
    payload = message.get("payload", {})
    raw_headers = payload.get("headers", [])
    headers = {h["name"].lower(): h["value"] for h in raw_headers}
    date, sender, subject = (
        " ".join(headers.get(name, "(unknown)").split())
        for name in ("date", "from", "subject")
    )
    body = extract_body(payload, service, message["id"]) or "(no readable body)"
    return MessageRecord(
        message_id=message.get("id", ""),
        thread_id=message.get("threadId", ""),
        date=date,
        sender=sender,
        subject=subject,
        body=body,
        headers=headers,
    )


def format_record(record):
    return (
        f"{'=' * 50}\nDATE: {record.date}\nFROM: {record.sender}\n"
        f"SUBJECT: {record.subject}\n{'-' * 50}\n{record.body}\n{'=' * 50}\n"
    )


def format_email(message, service):
    return format_record(build_record(message, service))


def write_decisions(path, records, decisions):
    fieldnames = [
        "message_id",
        "date",
        "from",
        "subject",
        "score",
        "reasons",
        "snippet",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record, decision in zip(records, decisions, strict=True):
            writer.writerow(
                {
                    "message_id": record.message_id,
                    "date": record.date,
                    "from": record.sender,
                    "subject": record.subject,
                    "score": decision.score,
                    "reasons": "; ".join(
                        f"{code} ({weight:+d})"
                        for code, weight in decision.reasons
                    ),
                    "snippet": re.sub(r"\s+", " ", record.body).strip()[:200],
                }
            )
    print(f"Saved filter report: {path} ({len(records)} rows)")


def summarize_decisions(
    kept: int, review: list[Decision], rejected: list[Decision]
):
    print(
        f"Filter: kept {kept}, review {len(review)}, rejected {len(rejected)}"
    )
    for label, decisions in (("review", review), ("rejected", rejected)):
        counts = Counter(
            code for decision in decisions for code in decision.reason_codes
        )
        if counts:
            print(
                f"  {label} reasons: "
                + ", ".join(f"{code}:{n}" for code, n in counts.most_common())
            )


def export(
    service,
    max_results,
    output,
    *,
    query=QUERY,
    filter_mode="off",
    rejects_path=None,
    review_path=None,
    threshold=3,
):
    ids = search(service, max_results, query)
    print(f"Found {len(ids)} matching emails.")
    if len(ids) >= max_results:
        print(
            f"  note: result cap reached ({max_results}); older matches were "
            f"not downloaded.",
            file=sys.stderr,
        )
    blocks = []
    kept_records = []
    rejected_records, rejected_decisions = [], []
    review_records, review_decisions = [], []
    for number, message_id in enumerate(ids, 1):
        try:
            message = (
                service.users()
                .messages()
                .get(userId="me", id=message_id, format="full")
                .execute(num_retries=RETRIES)
            )
            if filter_mode == "off":
                blocks.append(format_email(message, service))
                print(f"  [{number}/{len(ids)}] ok")
            else:
                record = build_record(message, service)
                decision = classify(record, threshold)
                if decision.verdict == "keep":
                    blocks.append(format_record(record))
                    kept_records.append(record)
                    print(f"  [{number}/{len(ids)}] keep")
                elif decision.verdict == "review":
                    review_records.append(record)
                    review_decisions.append(decision)
                    print(
                        f"  [{number}/{len(ids)}] review (score {decision.score}: "
                        f"{', '.join(decision.reason_codes)})"
                    )
                else:
                    rejected_records.append(record)
                    rejected_decisions.append(decision)
                    print(f"  [{number}/{len(ids)}] reject (score {decision.score})")
        except Exception as e: 
            print(f"  [{number}/{len(ids)}] skipped {message_id}: {e}", file=sys.stderr)
    if filter_mode != "off":
        summarize_decisions(
            len(kept_records), review_decisions, rejected_decisions
        )
        if rejects_path and rejected_records:
            write_decisions(rejects_path, rejected_records, rejected_decisions)
        elif rejects_path:
            print(f"No rejected emails; {rejects_path} left unchanged.")
        if review_path and review_records:
            write_decisions(review_path, review_records, review_decisions)
        elif review_path:
            print(f"No emails in review band; {review_path} left unchanged.")
    if not blocks:
        print(f"Nothing to write; {output} left unchanged.")
        return 0
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        errors="replace",
        dir=Path(output).resolve().parent,
        delete=False,
    ) as f:
        f.write("\n".join(blocks))
    os.replace(f.name, output)
    print(f"Wrote {len(blocks)} of {len(ids)} emails to {output}")
    return len(blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-results", type=int, default=MAX_RESULTS)
    parser.add_argument("--output", type=Path, default=HERE / "cleaned_orders.txt")
    parser.add_argument(
        "--query-mode",
        choices=QUERY_MODES,
        default="union",
        help="candidate query: legacy, subject-scoped, or scoped+broad (default)",
    )
    parser.add_argument("--after", metavar="YYYY/MM/DD", help="only newer mail")
    parser.add_argument("--before", metavar="YYYY/MM/DD", help="only older mail")
    parser.add_argument(
        "--exclude-promotions",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="add -category:promotions (default: off, to keep receipts filed there)",
    )
    parser.add_argument(
        "--query", help="override the generated Gmail query entirely"
    )
    parser.add_argument(
        "--print-query", action="store_true", help="print the Gmail query and exit"
    )
    parser.add_argument(
        "--count-only",
        action="store_true",
        help="report how many messages match without downloading them",
    )
    parser.add_argument(
        "--filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="drop non-order messages using email_filter (default: on)",
    )
    parser.add_argument(
        "--filter-threshold",
        type=int,
        default=3,
        help="minimum classifier score to keep a message (default: 3)",
    )
    parser.add_argument(
        "--rejects",
        type=Path,
        default=HERE / "rejected_orders.csv",
        help="CSV audit log for rejected messages",
    )
    parser.add_argument(
        "--review",
        type=Path,
        default=HERE / "review_orders.csv",
        help="CSV audit log for the uncertain review band",
    )
    args = parser.parse_args()
    if args.max_results < 1:
        parser.error("--max-results must be at least 1")
    try:
        query = args.query or build_query(
            args.query_mode,
            after=args.after,
            before=args.before,
            exclude_promotions=args.exclude_promotions,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.print_query:
        print(query)
        return

    try:
        service = get_service()
        if args.count_only:
            ids = search(service, args.max_results, query)
            print(
                f"{len(ids)} matching message(s) "
                f"(cap {args.max_results})."
            )
            return
        export(
            service,
            args.max_results,
            args.output,
            query=query,
            filter_mode="on" if args.filter else "off",
            rejects_path=args.rejects if args.filter else None,
            review_path=args.review if args.filter else None,
            threshold=args.filter_threshold,
        )
    except (GoogleAuthError, *API_ERRORS) as e:
        sys.exit(f"Gmail request failed: {e}")


if __name__ == "__main__":
    main()
