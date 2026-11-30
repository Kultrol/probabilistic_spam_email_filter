from bayes_spam_filter.preprocessing import tokenize
from bayes_spam_filter.records import Email


def test_tokenize_preserves_repeated_words_from_the_report() -> None:
    email = Email(subject="FREE offer?", body="Free meeting today.")

    assert tokenize(email) == ["free", "offer", "free", "meeting", "today"]


def test_tokenize_separates_html_elements_and_skips_scripts() -> None:
    email = Email(subject="News", body="<b>CAFÉ</b><p>Today</p><script>skip</script>")

    assert tokenize(email, body_is_html=True) == ["news", "café", "today"]
