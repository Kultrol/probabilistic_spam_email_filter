import re
from collections import Counter
from collections.abc import Collection, Iterable
from html.parser import HTMLParser
from itertools import groupby
from typing import Literal

from bayes_spam_filter.records import Email

type BodyFormat = Literal["text", "html", "auto"]


# Look for an HTML element or comment. An address like <pat@example.org>
# and ordinary less-than comparisons are still plain text.
_HTML_TAG = re.compile(
    r"<!--|<(?:!doctype\s+html|/?(?:html|head|title|body|div|span|p|br|a|b|i|u|strong|em|"
    r"font|img|table|tbody|tr|td|th|ul|ol|li|h[1-6]|blockquote|hr|pre|style|script|"
    r"article|section|header|footer|main|nav|aside|address|figure|figcaption|dl|dt|dd|"
    r"small|sup|sub|center|form|button|input|label|meta|link|code|abbr|time|mark))(?=[\s/>])",
    re.IGNORECASE,
)


class _BodyTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.fragments: list[str] = []
        self.hidden_tag: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self.hidden_tag = tag

    def handle_endtag(self, tag: str) -> None:
        if tag == self.hidden_tag:
            self.hidden_tag = None

    def handle_data(self, data: str) -> None:
        if self.hidden_tag is None:
            self.fragments.append(data)


def _visible_text(markup: str) -> str:
    parser = _BodyTextParser()
    parser.feed(markup)
    parser.close()
    # A tag can separate two words. Preserve that boundary when removing it.
    return " ".join(parser.fragments)


def tokenize(email: Email, *, body_is_html: bool = False) -> list[str]:
    """Join subject and body and keep each occurrence of an alphabetic run."""
    body = _visible_text(email.body) if body_is_html else email.body
    text = f"{email.subject} {body}".lower()
    return [
        "".join(run) for is_alpha, run in groupby(text, key=str.isalpha) if is_alpha
    ]


def preprocess_email(email: Email, *, body_format: BodyFormat = "auto") -> list[str]:
    """Select HTML handling for the body and apply the shared tokenizer."""
    if body_format not in {"auto", "text", "html"}:
        raise ValueError("Unknown body format.")
    if body_format != "text" and _HTML_TAG.search(email.subject):
        email = Email(subject=_visible_text(email.subject), body=email.body)
    is_html = body_format == "html" or (
        body_format == "auto" and bool(_HTML_TAG.search(email.body))
    )
    return tokenize(email, body_is_html=is_html)


def count_known_tokens(
    tokens: Iterable[str], vocabulary: Collection[str]
) -> Counter[str]:
    """Count recognized token occurrences while preserving multiplicity."""
    return Counter(word for word in tokens if word in vocabulary)
