from collections import Counter
from collections.abc import Collection, Iterable
from html.parser import HTMLParser
from itertools import groupby
from typing import Literal

from bayes_spam_filter.records import Email

type BodyFormat = Literal["text", "html", "auto"]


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


def tokenize(email: Email, *, body_is_html: bool = False) -> list[str]:
    """Join subject and body and keep each occurrence of an alphabetic run."""
    body = email.body
    if body_is_html:
        parser = _BodyTextParser()
        parser.feed(body)
        parser.close()
        body = " ".join(parser.fragments)

    text = f"{email.subject} {body}".lower()
    return [
        "".join(run) for is_alpha, run in groupby(text, key=str.isalpha) if is_alpha
    ]


def preprocess_email(email: Email, *, body_format: BodyFormat = "auto") -> list[str]:
    """Select HTML handling for the body and apply the shared tokenizer."""
    raise NotImplementedError


def count_known_tokens(
    tokens: Iterable[str], vocabulary: Collection[str]
) -> Counter[str]:
    """Count recognized token occurrences while preserving multiplicity."""
    raise NotImplementedError
