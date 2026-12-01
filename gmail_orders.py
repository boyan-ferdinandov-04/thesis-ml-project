"""Export purchase/order emails from Gmail to a cleaned plain-text file."""

import argparse
import base64
import html
import os
import re
import sys
import tempfile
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

SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
QUERY = (
    '("order confirmation" OR "thank you for your order" OR "receipt" OR "invoice" '
    'OR "purchase" OR "your order has been") -category:promotions'
)
MAX_RESULTS = 50
RETRIES = 5  # the client library backs off exponentially on 429, rate-limit 403 and 5xx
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
    """Return a MIME part's text, or "" if it is missing or cannot be decoded."""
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
    # UTF-8 strict decoding rejects other encodings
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


def search(service, max_results):
    ids, page_token = [], None
    while len(ids) < max_results:
        try:
            page = (
                service.users()
                .messages()
                .list(
                    userId="me",
                    q=QUERY,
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
        ids += [m["id"] for m in page.get("messages", [])]
        page_token = page.get("nextPageToken")
        if not page_token:
            break
    return ids[:max_results]


def format_email(message, service):
    payload = message.get("payload", {})
    headers = {h["name"].lower(): h["value"] for h in payload.get("headers", [])}
    date, sender, subject = (
        " ".join(headers.get(name, "(unknown)").split())
        for name in ("date", "from", "subject")
    )
    body = extract_body(payload, service, message["id"]) or "(no readable body)"
    return (
        f"{'=' * 50}\nDATE: {date}\nFROM: {sender}\nSUBJECT: {subject}\n"
        f"{'-' * 50}\n{body}\n{'=' * 50}\n"
    )


def export(service, max_results, output):
    ids = search(service, max_results)
    print(f"Found {len(ids)} matching emails.")
    blocks = []
    for number, message_id in enumerate(ids, 1):
        try:
            message = (
                service.users()
                .messages()
                .get(userId="me", id=message_id, format="full")
                .execute(num_retries=RETRIES)
            )
            blocks.append(format_email(message, service))
            print(f"  [{number}/{len(ids)}] ok")
        except Exception as e:  # one bad email must not lose the rest
            print(f"  [{number}/{len(ids)}] skipped {message_id}: {e}", file=sys.stderr)
    if not blocks:
        print(f"Nothing to write; {output} left unchanged.")
        return 0
    # Temp file + rename: an interrupted run never truncates the previous export (mode 0600).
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
    args = parser.parse_args()
    if args.max_results < 1:
        parser.error("--max-results must be at least 1")
    try:
        export(get_service(), args.max_results, args.output)
    except (GoogleAuthError, *API_ERRORS) as e:
        sys.exit(f"Gmail request failed: {e}")


if __name__ == "__main__":
    main()
