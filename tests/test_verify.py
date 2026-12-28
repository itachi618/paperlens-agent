from paperlens.models import Chunk, Claim
from paperlens.verify import verify_claims

CHUNKS = {
    "a::method::0": Chunk(
        "a::method::0", "a", "Paper A", "method",
        "The model accepts point clicks to correct segmentation mistakes.",
    )
}


def test_supported_claim_passes():
    claims = [Claim("The model accepts point clicks to correct mistakes.",
                    ["a::method::0"])]
    report = verify_claims(claims, CHUNKS)
    assert report.citation_coverage == 1.0
    assert report.unsupported == []


def test_fabricated_claim_is_flagged():
    claims = [Claim("The model achieves perfect accuracy on Mars rover images.",
                    ["a::method::0"])]
    report = verify_claims(claims, CHUNKS)
    assert report.citation_coverage == 0.0
    assert report.unsupported


def test_missing_citation_is_flagged():
    claims = [Claim("Anything at all.", ["nope::method::9"])]
    report = verify_claims(claims, CHUNKS)
    assert report.supported_claims == 0
    assert report.details[0]["missing_citations"] == ["nope::method::9"]


def test_quoted_span_check():
    claims = [Claim("It corrects mistakes.", ["a::method::0"],
                    quote="point clicks to correct segmentation mistakes")]
    assert verify_claims(claims, CHUNKS).citation_coverage == 1.0
    bad = [Claim("It corrects mistakes.", ["a::method::0"],
                 quote="this span does not exist anywhere")]
    report = verify_claims(bad, CHUNKS)
    assert report.citation_coverage == 0.0
    assert report.details[0]["reason"] == "quoted span not found in cited chunk"
