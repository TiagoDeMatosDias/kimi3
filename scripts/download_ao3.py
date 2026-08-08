#!/usr/bin/env python3
"""Download every work on an AO3 list/search page as a full .txt file.

    python scripts/download_ao3.py \
        -url "https://archiveofourown.org/works?work_search%5Bwords_from%5D=100000&..." \
        -output C:\\Users\\PC\\Downloads\\ao3

How it works: AO3 serves the entire work -- every chapter -- as a single file
from ``/downloads/<id>/<slug>.<ext>``.  It no longer offers plain ``.txt``, so
the script takes the HTML download (which contains the full work) and strips the
markup to text.  It walks the listing's pagination -- ``?page=2``, ``?page=3``,
... -- forward from the linked page, and for each work fetches the work page to
discover the download link, then fetches and converts it.  Files are named
``<Author> - <Title> [<id>].txt``.

Politeness is built in on purpose: a randomized delay between requests, a
descriptive User-Agent, retries with backoff, and long read timeouts (AO3
sometimes hangs or returns transient 5xx/525).  Re-runs skip works whose file
already exists (``--force`` to re-download).  Keep ``--delay`` at 3s or higher
for large lists -- AO3 is run by volunteers.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
import time
import urllib.parse
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE = "https://archiveofourown.org"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 "
    "(personal offline reader; polite, throttled)"
)

#: HTML elements that start on their own line in the text output.
_BLOCK_TAGS = {
    "p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "li",
    "ul", "ol", "hr", "br", "pre", "section", "article", "table", "tr",
    "dl", "dt", "dd", "center", "figure", "figcaption",
}


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "en"})
    return session


def get(session: requests.Session, url: str, *, params=None,
        timeout: int = 120, tries: int = 5) -> requests.Response:
    """GET with retry/backoff.

    Retries network errors, timeouts, 5xx/525 (transient) and 429 (rate limit).
    Permanent 4xx raise immediately so we do not burn retries on a dead work.
    """
    last: Exception | None = None
    for attempt in range(tries):
        try:
            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code == 429:
                wait = 30 + attempt * 20
                print(f"  rate limited (429); sleeping {wait}s...", file=sys.stderr)
                time.sleep(wait)
                continue
            if resp.status_code >= 500:  # includes Cloudflare 525/502/503
                raise requests.Timeout(f"server returned HTTP {resp.status_code}")
            resp.raise_for_status()
            return resp
        except requests.Timeout as exc:
            last = exc
            print(f"  timeout/5xx; retry {attempt + 1}/{tries}", file=sys.stderr)
        except requests.ConnectionError as exc:
            last = exc
            print(f"  connection error; retry {attempt + 1}/{tries}", file=sys.stderr)
        except requests.HTTPError:
            raise  # permanent 4xx
        time.sleep(4 * (attempt + 1))
    raise RuntimeError(f"could not fetch {url}: {last}")


def as_html(resp: requests.Response) -> str:
    """Decode an AO3 HTML payload as UTF-8.

    AO3 serves the download pages with ``Content-Type: text/html`` and *no*
    charset, so ``requests`` falls back to ISO-8859-1 and mojibakes every
    non-ASCII character (emoji, accents, curly quotes).  The site is UTF-8
    end to end, so decode the bytes explicitly.
    """
    return resp.content.decode("utf-8", errors="replace")


def parse_works(html: str) -> list[tuple[int, str, str]]:
    """Ordered ``(work_id, title, author)`` from the list-page blurbs."""
    soup = BeautifulSoup(html, "html.parser")
    out: list[tuple[int, str, str]] = []
    for li in soup.select('li[id^="work_"]'):
        m = re.fullmatch(r"work_(\d+)", li.get("id", ""))
        if not m:
            continue
        wid = int(m.group(1))
        title = ""
        h4 = li.select_one("h4.heading")
        if h4 is not None:
            link = h4.find("a", href=True)
            if link is not None:
                title = link.get_text(" ", strip=True)
        author = ""
        rel = li.find("a", rel="author")
        if rel is not None:
            author = rel.get_text(" ", strip=True)
        out.append((wid, title, author))
    return out


def paginate_url(base: str, page: int) -> str:
    """The same works-list URL for ``?page=N``.

    AO3 numbers every page of a works/search listing with ``?page=N``.  Building
    the URL from ``base`` (rather than scraping the ``rel="next"`` anchor, which
    some pages omit) preserves every search filter already in the query string.
    """
    parts = urllib.parse.urlsplit(base)
    query = [
        (k, v) for k, v in urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        if k != "page"
    ]
    query.append(("page", str(page)))
    return urllib.parse.urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urllib.parse.urlencode(query), parts.fragment)
    )


def page_in_url(url: str) -> int:
    """The ``page=N`` already in ``url``, or 1 when absent."""
    for k, v in urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query):
        if k == "page" and v.isdigit():
            return int(v)
    return 1


def find_download_href(html: str, want: str) -> str | None:
    """A work page's ``/downloads/<id>/<slug>.<want>`` link, if any."""
    soup = BeautifulSoup(html, "html.parser")
    for a in soup.select("a[href*='/downloads/']"):
        href = a.get("href", "")
        path = urllib.parse.urlparse(href).path
        if path.endswith(f".{want}"):
            return href
    return None


def html_to_text(html: str) -> str:
    """Strip the full-work HTML download down to readable plain text.

    AO3's export is minified -- ``</p><p>`` often runs straight together with no
    whitespace, and every sentence of prose sits in its own ``<p>``.  Text is
    split by inserting a newline before and after every block element (so each
    paragraph becomes its own line, no matter how cramped the source), then
    normalising whitespace, non-breaking spaces and blank lines.

    Only the story body (``<div id="chapters">``) is kept: everything before it
    is AO3's Preface block (Rating, Fandoms, Summary, tags, notes...), which is
    noise in a training corpus, so files open on the first chapter instead.
    """
    soup = BeautifulSoup(html, "html.parser")
    root = soup.select_one("div#chapters, div.chapters, div.chapter")
    if root is None:  # single-chapter work without a chapters container
        root = soup
    for tag in root(["script", "style", "nav"]):
        tag.decompose()
    for tag in root.find_all(True):
        if tag.name in _BLOCK_TAGS:
            tag.insert_before("\n")
            tag.append("\n")
    text = root.get_text()
    text = text.replace("\xa0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    out: list[str] = []
    for ln in lines:
        if not ln:
            if out and out[-1] != "":
                out.append("")
            continue
        out.append(ln)
    while out and out[-1] == "":
        out.pop()
    return "\n".join(out) + "\n"


def sanitize(name: str, limit: int = 90) -> str:
    """Make a string safe as a Windows filename."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    name = re.sub(r"\s+", " ", name).strip(" .")
    return name[:limit].rstrip(" .") or "untitled"


def download_work(session, wid: int, title: str, author: str, out_dir: Path) -> tuple[str, str]:
    """Fetch the full work and write it as text.  Returns (status, detail)."""
    page = as_html(get(session, f"{BASE}/works/{wid}", params={"view_adult": "true"}))
    href = find_download_href(page, "txt") or find_download_href(page, "html")
    if href is None:
        return "skipped", "no txt/html download link on the work page"
    html = as_html(get(session, urllib.parse.urljoin(BASE, href), timeout=180))
    text = html_to_text(html) if urllib.parse.urlparse(href).path.endswith(".html") else html
    filename = sanitize(f"{author} - {title} [{wid}]") + ".txt"
    path = out_dir / filename
    path.write_text(text, encoding="utf-8")
    return "saved", str(path)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Download every work on an AO3 list/search URL as a full "
                    ".txt (every chapter, via AO3's HTML download, converted to text).",
    )
    ap.add_argument("-url", "--url", required=True,
                    help="AO3 works list or search URL (quote it if it has & etc.)")
    ap.add_argument("-output", "--output", "--out", dest="output", required=True,
                    help="directory to write the .txt files into (created if missing)")
    ap.add_argument("--max-pages", type=int, default=100,
                    help="result pages to walk (default: 100)")
    ap.add_argument("--max-works", type=int, default=None,
                    help="stop after this many works (default: all found)")
    ap.add_argument("--delay", type=float, default=3.0,
                    help="politeness delay in seconds between requests")
    ap.add_argument("--force", action="store_true",
                    help="re-download works whose file already exists")
    args = ap.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    session = make_session()

    # -- collect the work list (all pages) ------------------------------
    # AO3 paginates every works/search listing with ``?page=N``; walk forward
    # from the linked page (page 2, 3, ...) by constructing each URL explicitly
    # so the search filters in ``--url`` are preserved.  Stop when a page adds
    # nothing new -- the last page, or a URL that is not a listing at all.
    works: list[tuple[int, str, str]] = []
    seen: set[int] = set()
    first = page_in_url(args.url)
    for i in range(args.max_pages):
        page = first + i
        url = args.url if i == 0 else paginate_url(args.url, page)
        html = as_html(get(session, url, params={"view_adult": "true"}))
        found = parse_works(html)
        fresh = [(w, t, a) for w, t, a in found if w not in seen]
        seen.update(w for w, _, _ in fresh)
        works.extend(fresh)
        print(f"page {page}: {len(found)} works ({len(fresh)} new)")
        if not fresh:
            break
        time.sleep(random.uniform(args.delay * 0.6, args.delay * 1.4))

    if not works:
        # The URL may have been a single work page rather than a list.
        m = re.search(r"/works/(\d+)", args.url)
        if m:
            works = [(int(m.group(1)), "", "")]
            print("no list found; treating the URL as a single work")
        else:
            print("no works found on the given URL")
            return 1

    if args.max_works:
        works = works[: args.max_works]
    print(f"\n{len(works)} work(s) to download")

    # -- download each work ---------------------------------------------
    stats = {"saved": 0, "skipped": 0, "failed": 0, "up-to-date": 0}
    for i, (wid, title, author) in enumerate(works, 1):
        label = f"{title} by {author} ({wid})" if (title or author) else str(wid)
        try:
            guess = out_dir / (sanitize(f"{author} - {title} [{wid}]") + ".txt")
            if guess.exists() and not args.force:
                print(f"[{i}/{len(works)}] {label}: already saved, skipping")
                stats["up-to-date"] += 1
            else:
                status, info = download_work(session, wid, title, author, out_dir)
                print(f"[{i}/{len(works)}] {label}: {status} -> {info}")
                stats[status] = stats.get(status, 0) + 1
        except Exception as exc:
            stats["failed"] += 1
            print(f"[{i}/{len(works)}] {label}: FAILED ({exc})", file=sys.stderr)
        if i < len(works):
            time.sleep(random.uniform(args.delay * 0.6, args.delay * 1.4))

    print(f"\ndone: {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
