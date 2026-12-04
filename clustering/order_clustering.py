from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: always save the figure, never block on a window

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parent / "cleaned_orders.txt"
DEFAULT_OUTDIR = HERE

DELIMITER = re.compile(r"(?m)^={50}[ \t]*$")
HEADER = re.compile(
    r"^DATE:[ \t]*(?P<date>.*)\n"
    r"FROM:[ \t]*(?P<sender>.*)\n"
    r"SUBJECT:[ \t]*(?P<subject>.*)\n"
    r"-+[ \t]*(?:\n|$)",
    re.MULTILINE,
)
URL = re.compile(r"https?://\S+")
WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class Email:

    index: int
    date: str
    sender: str
    subject: str
    body: str
    raw: str


@dataclass
class SweepRow:

    scope: str
    k: int
    inertia: float
    silhouette: float
    min_size: int
    max_size: int
    search: str = "requested"


def load_emails(path: Path, min_chars: int = 40) -> list[Email]:
    text = path.read_text(encoding="utf-8")
    emails: list[Email] = []
    for chunk in DELIMITER.split(text):
        chunk = chunk.strip()
        if len(chunk) < min_chars:
            continue
        match = HEADER.search(chunk)
        if match:
            date = match["date"].strip()
            sender = match["sender"].strip()
            subject = match["subject"].strip()
            body = chunk[match.end() :].strip()
        else:
            date = sender = subject = ""
            body = chunk
        emails.append(
            Email(
                index=len(emails) + 1,
                date=date,
                sender=sender,
                subject=subject,
                body=body,
                raw=chunk,
            )
        )
    return emails


def text_view(email: Email, scope: str, strip_urls: bool) -> str:
    text = email.raw if scope == "full" else email.body
    return URL.sub(" ", text) if strip_urls else text


def vectorise(texts: list[str], ngram_max: int) -> tuple[TfidfVectorizer, Any]:
    vectorizer = TfidfVectorizer(
        max_df=0.8,
        min_df=2,
        stop_words="english",
        ngram_range=(1, ngram_max),
    )
    matrix = vectorizer.fit_transform(texts)
    empty = np.flatnonzero(matrix.getnnz(axis=1) == 0)
    if len(empty):
        print(
            f"  warning: {len(empty)} email(s) became empty after preprocessing "
            f"(rows {', '.join(str(i + 1) for i in empty[:10])}"
            f"{'...' if len(empty) > 10 else ''})",
            file=sys.stderr,
        )
    return vectorizer, matrix


def run_sweep(
    scope: str,
    matrix,
    k_min: int,
    k_max: int,
    search: str = "requested",
) -> tuple[list[SweepRow], dict[int, KMeans]]:
    rows: list[SweepRow] = []
    models: dict[int, KMeans] = {}
    n_samples = matrix.shape[0]
    for k in range(k_min, k_max + 1):
        if k >= n_samples:
            print(
                f"  skipped k={k}: need k < {n_samples} emails, found {n_samples}",
                file=sys.stderr,
            )
            break
        model = KMeans(n_clusters=k, random_state=42, n_init="auto").fit(matrix)
        sizes = np.bincount(model.labels_, minlength=k)
        rows.append(
            SweepRow(
                scope=scope,
                k=k,
                inertia=float(model.inertia_),
                silhouette=float(
                    silhouette_score(matrix, model.labels_, metric="cosine")
                ),
                min_size=int(sizes.min()),
                max_size=int(sizes.max()),
                search=search,
            )
        )
        models[k] = model
    return rows, models


def print_sweep(rows: list[SweepRow], title: str) -> None:
    if not rows:
        print(f"\n{title}: no k values could be evaluated.")
        return
    print(f"\n{title}")
    print(f"{'k':>3}  {'inertia':>10}  {'silhouette':>10}  {'min':>4}  {'max':>4}")
    for row in rows:
        print(
            f"{row.k:>3}  {row.inertia:>10.4f}  {row.silhouette:>10.4f}  "
            f"{row.min_size:>4}  {row.max_size:>4}"
        )


def plot_sweep(
    series: list[tuple[str, list[SweepRow]]],
    path: Path,
    title: str,
) -> None:
    if not any(rows for _, rows in series):
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    x_max = max((row.k for _, rows in series for row in rows), default=0)
    for label, rows in series:
        if not rows:
            continue
        ks = [row.k for row in rows]
        scores = [row.silhouette for row in rows]
        ax.plot(ks, scores, marker="o", linewidth=1.8, label=label)
        best = max(rows, key=lambda row: row.silhouette)
        ax.scatter(
            [best.k],
            [best.silhouette],
            s=110,
            facecolors="none",
            edgecolors="black",
            linewidths=1.4,
            zorder=5,
        )
        ax.annotate(
            f"k={best.k}\n{best.silhouette:.3f}",
            (best.k, best.silhouette),
            textcoords="offset points",
            xytext=(-8, 8) if best.k == x_max else (8, 8),
            ha="right" if best.k == x_max else "left",
            fontsize=8,
        )
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score (cosine distance)")
    ax.set_title(title, pad=12)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.margins(x=0.06, y=0.12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved plot: {path}")


def sender_name(email: Email) -> str:
    name = email.sender.split("<", 1)[0].strip().strip('"').strip()
    return name or email.sender or "(unknown)"


def snippet(text: str, limit: int) -> str:
    text = WHITESPACE.sub(" ", text).strip()
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "..."


def report_clusters(
    emails: list[Email],
    texts: list[str],
    vectorizer: TfidfVectorizer,
    matrix,
    model: KMeans,
    top_terms: int,
    n_snippets: int,
    snippet_chars: int,
) -> None:
    terms = vectorizer.get_feature_names_out()
    centers = model.cluster_centers_
    labels = model.labels_

    print("\nCluster sizes:", end="")
    for cluster, size in enumerate(np.bincount(labels, minlength=model.n_clusters)):
        print(f" {cluster}:{size}", end="")
    print()

    for cluster in range(model.n_clusters):
        members = np.flatnonzero(labels == cluster)
        print(f"\nCluster {cluster} - {len(members)} email(s)")

        weights = centers[cluster]
        order = [int(i) for i in np.argsort(-weights) if weights[i] > 0][:top_terms]
        print("  top terms: " + ", ".join(terms[i] for i in order))

        senders = Counter(sender_name(emails[i]) for i in members)
        print(
            "  senders: "
            + ", ".join(f"{name} ({count})" for name, count in senders.most_common(3))
        )

        similarities = cosine_similarity(
            matrix[members], centers[cluster].reshape(1, -1)
        ).ravel()
        for rank, position in enumerate(
            np.argsort(-similarities)[:n_snippets], start=1
        ):
            email = emails[members[position]]
            print(
                f"  [{rank}] email #{email.index} | sim={similarities[position]:.3f} "
                f"| {sender_name(email)} | {email.subject}"
            )
            print(
                f"      {snippet(email.body or texts[members[position]], snippet_chars)}"
            )


def write_cluster_csv(
    path: Path,
    emails: list[Email],
    model: KMeans,
    snippet_chars: int,
) -> None:
    fieldnames = [
        "email_id",
        "cluster",
        "date",
        "from",
        "subject",
        "n_chars",
        "snippet",
    ]
    rows = [
        {
            "email_id": email.index,
            "cluster": int(label),
            "date": email.date,
            "from": email.sender,
            "subject": email.subject,
            "n_chars": len(email.raw),
            "snippet": snippet(email.body or email.raw, snippet_chars),
        }
        for email, label in zip(emails, model.labels_, strict=True)
    ]
    rows.sort(key=lambda row: (row["cluster"], row["email_id"]))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved cluster mapping: {path} ({len(rows)} rows)")


def write_scores_csv(path: Path, rows: list[SweepRow]) -> None:
    fieldnames = [
        "search",
        "text_view",
        "k",
        "inertia",
        "silhouette",
        "min_cluster_size",
        "max_cluster_size",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "search": row.search,
                    "text_view": row.scope,
                    "k": row.k,
                    "inertia": f"{row.inertia:.6f}",
                    "silhouette": f"{row.silhouette:.6f}",
                    "min_cluster_size": row.min_size,
                    "max_cluster_size": row.max_size,
                }
            )
    print(f"Saved sweep scores: {path}")


def report_requested_k(
    *,
    outdir: Path,
    emails: list[Email],
    scope: str,
    matrix,
    vectorizer: TfidfVectorizer,
    texts: list[str],
    models: dict[int, KMeans],
    ks: list[int],
    top_terms: int,
    n_snippets: int,
    snippet_chars: int,
) -> None:
    valid = [k for k in ks if k < len(emails)]
    for k in ks:
        if k >= len(emails):
            print(f"\nSkipped k={k} for text view '{scope}': need k < {len(emails)}.")
    if not valid:
        return

    print(f"\n{'=' * 74}\nReported k values - text view '{scope}'\n{'=' * 74}")
    print(
        f"{'k':>3}  {'silhouette':>10}  {'clusters':>8}  {'singletons':>10}  "
        f"{'min':>4}  {'median':>6}  {'max':>4}"
    )
    fitted_by_k: dict[int, KMeans] = {}
    for k in valid:
        fitted = models.get(k)
        if fitted is None:
            fitted = KMeans(n_clusters=k, random_state=42, n_init="auto").fit(matrix)
        fitted_by_k[k] = fitted
        sizes = np.bincount(fitted.labels_, minlength=k)
        print(
            f"{k:>3}  {silhouette_score(matrix, fitted.labels_, metric='cosine'):>10.4f}  "
            f"{k:>8}  {int((sizes == 1).sum()):>10}  {int(sizes.min()):>4}  "
            f"{float(np.median(sizes)):>6.1f}  {int(sizes.max()):>4}"
        )

    for k in valid:
        print(f"\n{'-' * 74}\nCluster report: text view = {scope}, k = {k}\n{'-' * 74}")
        report_clusters(
            emails,
            texts,
            vectorizer,
            matrix,
            fitted_by_k[k],
            top_terms,
            n_snippets,
            snippet_chars,
        )
        write_cluster_csv(
            outdir / f"order_clusters_{scope}_k{k}.csv",
            emails,
            fitted_by_k[k],
            snippet_chars,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument(
        "--text-scope",
        choices=("full", "body", "both"),
        default="both",
        help="vectorise the whole record, the body only, or compare both",
    )
    parser.add_argument(
        "--ngram-max",
        type=int,
        choices=(1, 2),
        default=1,
        help="use unigrams (1) or unigrams + bigrams (2)",
    )
    parser.add_argument(
        "--strip-urls",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="remove http(s) URLs before vectorising (default: on)",
    )
    parser.add_argument("--k-min", type=int, default=5)
    parser.add_argument("--k-max", type=int, default=15)
    parser.add_argument(
        "--k-diagnostic-max",
        type=int,
        default=None,
        help="if the best k sits at --k-max, probe up to this k as a diagnostic "
        "(default: 25, disabled when --k-max >= 25; 0 disables)",
    )
    parser.add_argument("--top-terms", type=int, default=12)
    parser.add_argument("--snippets", type=int, default=3)
    parser.add_argument("--snippet-chars", type=int, default=300)
    parser.add_argument(
        "--report-k",
        type=int,
        nargs="+",
        default=None,
        metavar="K",
        help="also print full cluster reports and CSVs for these k values, "
        "for every text view being evaluated",
    )
    args = parser.parse_args(argv)
    if args.k_min < 2:
        parser.error("--k-min must be at least 2")
    if args.k_max <= args.k_min:
        parser.error("--k-max must be greater than --k-min")
    if args.k_diagnostic_max is None:
        args.k_diagnostic_max = 25 if args.k_max < 25 else 0
    if args.k_diagnostic_max and args.k_diagnostic_max <= args.k_max:
        parser.error("--k-diagnostic-max must be 0 or greater than --k-max")
    if args.report_k:
        if any(k < 2 for k in args.report_k):
            parser.error("--report-k values must be at least 2")
        args.report_k = sorted(set(args.report_k))
    if args.top_terms < 1 or args.snippets < 1 or args.snippet_chars < 20:
        parser.error("counts must be positive and --snippet-chars at least 20")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if not args.input.exists():
        sys.exit(f"Input file not found: {args.input}")
    try:
        emails = load_emails(args.input)
    except (OSError, UnicodeDecodeError) as exc:
        sys.exit(f"Could not read {args.input}: {exc}")
    if not emails:
        sys.exit(f"No emails found in {args.input}; is the delimiter correct?")
    if args.k_max >= len(emails):
        sys.exit(
            f"Need more than k_max={args.k_max} emails to form that many clusters; "
            f"found {len(emails)}."
        )

    scopes = ("full", "body") if args.text_scope == "both" else (args.text_scope,)
    print(f"Loaded {len(emails)} emails from {args.input}")
    print(
        f"Vectoriser: max_df=0.8, min_df=2, stop_words='english', "
        f"ngram_range=(1, {args.ngram_max}), strip_urls={args.strip_urls}"
    )

    args.outdir.mkdir(parents=True, exist_ok=True)
    matrices = {}
    vectorizers = {}
    texts_by_scope = {}
    rows_by_scope: dict[str, list[SweepRow]] = {}
    models_by_scope: dict[str, dict[int, KMeans]] = {}
    all_rows: list[SweepRow] = []

    for scope in scopes:
        texts = [text_view(email, scope, args.strip_urls) for email in emails]
        try:
            vectorizer, matrix = vectorise(texts, args.ngram_max)
        except ValueError as exc:
            sys.exit(f"TF-IDF failed for text view '{scope}': {exc}")
        if matrix.shape[1] == 0:
            sys.exit(f"TF-IDF produced an empty vocabulary for text view '{scope}'.")

        print(
            f"\nText view '{scope}': {matrix.shape[0]} documents, "
            f"{matrix.shape[1]} features"
        )
        rows, models = run_sweep(scope, matrix, args.k_min, args.k_max)
        print_sweep(rows, f"K-Means sweep (text view: {scope})")

        texts_by_scope[scope] = texts
        matrices[scope] = matrix
        vectorizers[scope] = vectorizer
        rows_by_scope[scope] = rows
        models_by_scope[scope] = models
        all_rows.extend(rows)

    if not all_rows:
        sys.exit("No k values could be evaluated; check --k-min/--k-max.")

    plot_path = args.outdir / "silhouette_curve.png"
    plot_sweep(
        [(scope, rows_by_scope.get(scope, [])) for scope in scopes],
        plot_path,
        f"TF-IDF + K-Means: silhouette vs k (ngram_range=(1, {args.ngram_max}))",
    )

    best = max(all_rows, key=lambda row: row.silhouette)
    scope = best.scope
    model = models_by_scope[scope][best.k]
    matrix = matrices[scope]
    print(
        f"\n{'=' * 74}\n"
        f"Best configuration: text view = {scope}, k = {best.k}, "
        f"silhouette = {best.silhouette:.4f}\n{'=' * 74}"
    )
    report_clusters(
        emails,
        texts_by_scope[scope],
        vectorizers[scope],
        matrix,
        model,
        args.top_terms,
        args.snippets,
        args.snippet_chars,
    )

    csv_path = args.outdir / "order_clusters.csv"
    write_cluster_csv(csv_path, emails, model, args.snippet_chars)

    if args.report_k:
        for report_scope in scopes:
            report_requested_k(
                outdir=args.outdir,
                emails=emails,
                scope=report_scope,
                matrix=matrices[report_scope],
                vectorizer=vectorizers[report_scope],
                texts=texts_by_scope[report_scope],
                models=models_by_scope[report_scope],
                ks=args.report_k,
                top_terms=args.top_terms,
                n_snippets=args.snippets,
                snippet_chars=args.snippet_chars,
            )

    score_rows = list(all_rows)
    if (
        best.k == args.k_max
        and args.k_diagnostic_max
        and args.k_diagnostic_max > args.k_max
    ):
        print(
            f"\nNote: the best k sits at the requested boundary (k={best.k}). "
            f"Probing k={args.k_max + 1}..{args.k_diagnostic_max} for text view "
            f"'{scope}' as a diagnostic; the reported clustering stays at k={best.k}."
        )
        diagnostic, _ = run_sweep(
            scope, matrix, args.k_max + 1, args.k_diagnostic_max, search="diagnostic"
        )
        if diagnostic:
            print_sweep(
                diagnostic,
                f"Diagnostic sweep (text view: {scope}; not used for selection)",
            )
            plot_sweep(
                [(f"{scope} (diagnostic)", diagnostic)],
                args.outdir / "silhouette_curve_diagnostic.png",
                f"Diagnostic sweep: k={args.k_max + 1}..{diagnostic[-1].k}",
            )
            diagnostic_best = max(diagnostic, key=lambda row: row.silhouette)
            print(
                f"Diagnostic best: k={diagnostic_best.k}, "
                f"silhouette={diagnostic_best.silhouette:.4f}."
            )
            score_rows.extend(diagnostic)

    write_scores_csv(args.outdir / "silhouette_scores.csv", score_rows)
    print(
        "\nCaveats: cosine silhouette on sparse TF-IDF is a diagnostic, while "
        "K-Means itself optimises Euclidean distance; small clusters (2-3 docs) "
        "can score well by isolating one sender; sender names and boilerplate "
        "footers remain in the body, so clusters may track merchants rather than "
        "product categories."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
