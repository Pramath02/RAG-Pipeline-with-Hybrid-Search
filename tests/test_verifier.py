import pytest

from app.generation.verifier import numbers, quote_exists, verify
from app.models import Chunk, Citation, Claim, Draft

SOURCE = Chunk(
    id="1",
    doc_id="d",
    source="handbook.md",
    index=0,
    heading="Leave > ERR-4012",
    text="Employees receive **25 days** of paid leave.\nThe limit is 2.5 days’ notice, or 1,500 €.",
)


def check(claim: str, *citations: Citation, support: float = 1.0):
    draft = Draft(answerable=True, claims=[Claim(text=claim, citations=list(citations))])
    return verify(draft, [SOURCE], lambda pairs: [support] * len(pairs), 3, 0.5)


def cite(quote: str, source_id: int = 1) -> Citation:
    return Citation(source_id=source_id, quote=quote)


@pytest.mark.parametrize(
    "quote",
    [
        "Employees receive 25 days of paid leave",
        "employees  receive 25 days of paid leave.",
        "leave. The limit is 2.5 days' notice",
    ],
)
def test_harmless_formatting_differences_are_accepted(quote):
    assert quote_exists(quote, SOURCE.text)


@pytest.mark.parametrize(
    "quote",
    ["Employees receive 30 days of paid leave", "5 days of paid leave", "5 days' notice", ""],
)
def test_changed_or_partial_quotes_are_not_found(quote):
    assert not quote_exists(quote, SOURCE.text)


def test_numbers_treats_words_and_digits_alike():
    assert numbers("sixteen weeks") == numbers("16 weeks") == {"16"}
    assert numbers("1,500 EUR and 2.5 days") == {"1500", "2.5"}
    assert numbers("one of the managers") == set()


def test_supported_claim_is_kept():
    verified, rejected = check("Leave is 25 days.", cite("Employees receive 25 days"))
    assert len(verified) == 1 and not rejected


def test_number_from_the_heading_counts_as_evidence():
    verified, _ = check("ERR-4012 concerns leave.", cite("Employees receive 25 days"))
    assert verified


@pytest.mark.parametrize(
    ("claim", "citations", "support", "reason"),
    [
        ("Leave is unlimited.", [cite("Employees receive unlimited leave")], 1, "does not appear"),
        ("Leave is 30 days.", [cite("Employees receive 25 days")], 1, "Number not in"),
        ("Leave is 25 days.", [cite("Employees receive 25 days", 7)], 1, "does not exist"),
        ("Leave is 25 days.", [cite("Employees receive 25 days", 0)], 1, "does not exist"),
        ("Leave is 25 days.", [cite("25 days")], 1, "too short"),
        ("Leave is generous.", [], 1, "No citation"),
        ("Cars are free.", [cite("Employees receive 25 days")], 0.1, "not about this claim"),
    ],
)
def test_unsupported_claims_are_rejected_with_a_reason(claim, citations, support, reason):
    verified, rejected = check(claim, *citations, support=support)
    assert not verified
    assert reason in rejected[0].reason


def test_a_bad_citation_is_dropped_but_a_good_one_keeps_the_claim():
    good, bad = cite("Employees receive 25 days"), cite("this was never written")
    verified, _ = check("Leave is 25 days.", bad, good)
    assert verified[0].citations == [good]
