"""
online.py
=========
Online capabilities for J.A.R.V.I.S.: web search, Wikipedia summaries, and
page fetching.

Everything is gated by the existing connectivity check, so offline behaviour
is unchanged. Parsing is intentionally lightweight (regex + stdlib) to avoid
new dependencies.
"""

import html
import re
from urllib.parse import quote

import requests

from jarvis.actions import is_network_available

USER_AGENT = 'Mozilla/5.0 (J.A.R.V.I.S. Offline-First Assistant)'
TIMEOUT = 6.0
MAX_CHARS = 2000
OFFLINE_MSG = 'This requires an internet connection, sir. The system is currently offline.'


def _clean(text: str) -> str:
    """Strip HTML tags/entities and collapse whitespace."""
    text = re.sub(r'<[^>]+>', ' ', text)
    text = html.unescape(text)
    return re.sub(r'\s+', ' ', text).strip()


def _parse_duckduckgo(html_text: str, limit: int) -> list[tuple[str, str]]:
    titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', html_text, re.S)
    snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', html_text, re.S)
    results: list[tuple[str, str]] = []
    for i, title in enumerate(titles[:limit]):
        snippet = snippets[i] if i < len(snippets) else ''
        results.append((_clean(title), _clean(snippet)))
    return results


def search_web(query: str, limit: int = 5) -> str:
    """Search the web and return a compact text result list."""
    q = (query or '').strip()
    if not q:
        return 'Please specify a search query, sir.'
    if not is_network_available():
        return OFFLINE_MSG

    try:
        res = requests.get(
            'https://html.duckduckgo.com/html/',
            params={'q': q},
            headers={'User-Agent': USER_AGENT},
            timeout=TIMEOUT,
        )
        results = _parse_duckduckgo(res.text, limit)
    except Exception as exc:
        return f'Web search failed: {exc}'

    if not results:
        return wiki_summary(q)

    lines = [f'{i + 1}. {title} — {snippet}' for i, (title, snippet) in enumerate(results)]
    return 'Search results: ' + ' | '.join(lines)


def wiki_summary(topic: str, lang: str = 'en') -> str:
    """Return a two-sentence Wikipedia summary for a topic."""
    t = (topic or '').strip()
    if not t:
        return 'Please specify a topic, sir.'
    if not is_network_available():
        return OFFLINE_MSG

    try:
        res = requests.get(
            f'https://{lang}.wikipedia.org/api/rest_v1/page/summary/{quote(t)}',
            headers={'User-Agent': USER_AGENT},
            timeout=TIMEOUT,
        )
        extract = res.json().get('extract', '')
    except Exception as exc:
        return f'Wikipedia lookup failed: {exc}'

    return extract or f'I could not find a Wikipedia summary for {t}, sir.'


def fetch_page(url: str, max_chars: int = MAX_CHARS) -> str:
    """Fetch a page and return cleaned text (truncated)."""
    target = (url or '').strip()
    if not target:
        return 'Please specify a URL, sir.'
    if not is_network_available():
        return OFFLINE_MSG
    if not target.startswith(('http://', 'https://')):
        target = 'https://' + target

    try:
        res = requests.get(url=target, headers={'User-Agent': USER_AGENT}, timeout=TIMEOUT)
        text = _clean(res.text)
    except Exception as exc:
        return f'Could not fetch {target}: {exc}'

    if not text:
        return f'No readable text found at {target}, sir.'
    return text[:max_chars] + ('...' if len(text) > max_chars else '')


def summarize(text: str, max_chars: int = MAX_CHARS) -> str:
    """Return the first `max_chars` of cleaned text (simple extractive summary)."""
    cleaned = _clean(text or '')
    return cleaned[:max_chars] + ('...' if len(cleaned) > max_chars else '')
