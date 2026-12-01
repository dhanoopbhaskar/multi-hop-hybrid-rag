"""Tests for the free-corpus preparation helpers."""

from scripts.prepare_datasets import (
    _latest_annual_fact,
    build_golden_dataset,
    merge_documents,
    normalize_rfc_text,
    parse_pubmed_xml,
    parse_rfc_header,
    promote_sec_headings,
    pubmed_record_to_markdown,
    sec_financial_highlights,
    strip_empty_tables,
)
from src.utils.json_response import parse_json_response


def test_parse_json_response_handles_markdown_fences():
    text = '```json\n{"answer": "ok", "citations": [[1]]}\n```'
    assert parse_json_response(text) == {
        "answer": "ok",
        "citations": [[1]],
    }


def test_parse_json_response_handles_leading_prose():
    text = 'Here is the result:\n{"answer": "ok"}\nDone.'
    assert parse_json_response(text) == {"answer": "ok"}


def test_sec_financial_highlights_lists_xbrl_facts():
    metrics = {
        "revenue": {
            "value": 478_834_000_000,
            "end": "2026-09-26",
        },
        "net_income": {
            "value": 132_175_000_000,
            "end": "2026-09-26",
        },
    }

    highlights = sec_financial_highlights(
        metrics, 2026, "2026-09-26", company="Apple Inc."
    )

    assert "## Financial Highlights" in highlights
    assert "Company: Apple Inc." in highlights
    assert "Total revenue: $478.834 billion" in highlights
    assert "Net income: $132.175 billion" in highlights
    assert "Fiscal year: 2026" in highlights


def test_promote_sec_headings_adds_markdown_levels():
    markdown = (
        "Cover page\n"
        "PART I\n"
        "Item 1. Business\n"
        "Body text.\n"
        "Item 1A. Risk Factors\n"
    )

    promoted = promote_sec_headings(markdown)

    assert "# PART I" in promoted
    assert "## Item 1. Business" in promoted
    assert "## Item 1A. Risk Factors" in promoted
    assert "Cover page" in promoted


def test_promote_sec_headings_is_idempotent():
    markdown = "## Item 1. Business\nBody\n"
    assert promote_sec_headings(markdown) == markdown


def test_strip_empty_tables_only_drops_empty_blocks():
    markdown = (
        "|    |    |\n"
        "|----|----|\n"
        "\n"
        "Real text\n"
        "\n"
        "| Year | Revenue |\n"
        "|------|---------|\n"
        "| 2024 | $1B     |\n"
    )

    cleaned = strip_empty_tables(markdown)

    assert "|    |    |" not in cleaned
    assert "Real text" in cleaned
    assert "Year" in cleaned and "Revenue" in cleaned
    assert "2024" in cleaned and "$1B" in cleaned


def test_strip_empty_tables_collapses_repeated_merged_cells():
    markdown = (
        "| Total net sales | Total net sales | Total net sales | $ | 478,834 |\n"
        "|-----------------|-----------------|-----------------|---|---------|\n"
    )

    cleaned = strip_empty_tables(markdown)

    assert cleaned.count("Total net sales") == 1
    assert "| Total net sales | $ | 478,834 |" in cleaned


def test_parse_rfc_header_reads_title_and_date():
    text = (
        "Internet Engineering Task Force (IETF)                     R. Fielding\n"
        "Request for Comments: 9110                                         Adobe\n"
        "Category: Standards Track                                      June 2022\n"
        "ISSN: 2070-1721\n"
        "\n"
        "                             HTTP Semantics\n"
        "\n"
        "Abstract\n"
    )

    header = parse_rfc_header(text)

    assert header == {
        "number": "9110",
        "title": "HTTP Semantics",
        "published": "June 2022",
    }


def test_parse_rfc_header_falls_back_to_running_header():
    text = (
        "Internet Engineering Task Force (IETF)                     R. Fielding\n"
        "Request for Comments: 9110                                         Adobe\n"
        "RFC 9110                        HTTP Semantics                  June 2022\n"
    )

    header = parse_rfc_header(text)

    assert header["number"] == "9110"
    assert header["title"] == "HTTP Semantics"
    assert header["published"] == "June 2022"


def test_normalize_rfc_removes_pagination_and_adds_headings():
    text = (
        "RFC 9110                        HTTP Semantics                  June 2022\n"
        "\n"
        "1. Introduction\n"
        "\n"
        "Some prose.\n"
        "\f"
        "RFC 9110                        HTTP Semantics                  June 2022\n"
        "1.1. About This Document\n"
        "\n"
        "More prose.                              [Page 3]\n"
    )

    normalized = normalize_rfc_text(text)

    assert "\f" not in normalized
    assert "[Page 3]" not in normalized
    assert "## 1. Introduction" in normalized
    assert "### 1.1. About This Document" in normalized


PUBMED_XML = """<?xml version="1.0"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>12345678</PMID>
      <Article>
        <ArticleTitle>Effect of <i>Test Drug</i> on Outcomes</ArticleTitle>
        <Abstract>
          <AbstractText Label="BACKGROUND">Disease burden is high.</AbstractText>
          <AbstractText Label="METHODS">We randomized 100 patients.</AbstractText>
        </Abstract>
        <Journal>
          <Title>Journal of Testing</Title>
          <ISOAbbreviation>J Test</ISOAbbreviation>
          <JournalIssue>
            <PubDate><Year>2021</Year><Month>Mar</Month></PubDate>
          </JournalIssue>
        </Journal>
        <AuthorList>
          <Author><LastName>Doe</LastName><Initials>J</Initials></Author>
        </AuthorList>
        <PublicationTypeList>
          <PublicationType>Randomized Controlled Trial</PublicationType>
        </PublicationTypeList>
      </Article>
      <KeywordList><Keyword>testing</Keyword></KeywordList>
    </MedlineCitation>
    <PubmedData>
      <ArticleIdList>
        <ELocationID EIdType="doi">10.1000/test</ELocationID>
      </ArticleIdList>
    </PubmedData>
  </PubmedArticle>
</PubmedArticleSet>
"""


def test_parse_pubmed_xml_reads_structured_abstract():
    records = parse_pubmed_xml(PUBMED_XML)

    assert len(records) == 1
    record = records[0]
    assert record["pmid"] == "12345678"
    assert record["title"] == "Effect of Test Drug on Outcomes"
    assert record["journal"] == "Journal of Testing"
    assert record["year"] == "2021"
    assert record["doi"] == "10.1000/test"
    assert record["abstract_parts"][0]["label"] == "BACKGROUND"
    assert record["abstract_parts"][1]["text"].startswith("We randomized")
    assert record["authors"] == ["Doe J"]


def test_pubmed_markdown_labels_objective_and_pmid():
    record = parse_pubmed_xml(PUBMED_XML)[0]

    markdown = pubmed_record_to_markdown(record)

    assert "Effect of Test Drug on Outcomes (PMID 12345678)" in markdown
    assert "## Publication Metadata" in markdown
    assert "- Journal: Journal of Testing" in markdown
    assert "### Background and Objective" in markdown
    assert "### Methods" in markdown


def test_latest_annual_fact_ignores_quarters_and_picks_latest_year():
    facts = {
        "facts": {
            "us-gaap": {
                "ResearchAndDevelopmentExpense": {
                    "units": {
                        "USD": [
                            {
                                "form": "10-K",
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "val": 100,
                                "fy": 2023,
                                "filed": "2024-02-01",
                            },
                            {
                                "form": "10-K",
                                "start": "2024-01-01",
                                "end": "2024-12-31",
                                "val": 150,
                                "fy": 2024,
                                "filed": "2025-02-01",
                            },
                            {
                                "form": "10-Q",
                                "start": "2025-01-01",
                                "end": "2025-03-31",
                                "val": 999,
                                "fy": 2025,
                                "filed": "2025-05-01",
                            },
                        ]
                    }
                }
            }
        }
    }

    fact = _latest_annual_fact(
        facts, ("ResearchAndDevelopmentExpense",)
    )

    assert fact is not None
    assert fact["value"] == 150
    assert fact["end"] == "2024-12-31"


def test_merge_documents_replaces_selected_sources_only():
    existing = [
        {"doc_id": "sec_a", "source": "sec"},
        {"doc_id": "rfc_1", "source": "rfc"},
    ]
    fresh = [{"doc_id": "sec_b", "source": "sec"}]

    merged = merge_documents(existing, fresh, ["sec"])

    assert [doc["doc_id"] for doc in merged] == ["rfc_1", "sec_b"]


def test_build_golden_dataset_uses_manifest_facts():
    documents = [
        {
            "doc_id": "sec_aapl_10k_fy2024",
            "source": "sec",
            "metadata": {
                "ticker": "AAPL",
                "company": "Apple Inc.",
                "form": "10-K",
                "fiscal_year": 2024,
                "metrics": {
                    "revenue": {
                        "value": 100_000_000_000,
                        "formatted": "$100.000 billion",
                        "end": "2024-09-28",
                    },
                    "research_and_development": {
                        "value": 30_000_000_000,
                        "formatted": "$30.000 billion",
                        "end": "2024-09-28",
                    },
                    "net_income": {
                        "value": 90_000_000_000,
                        "formatted": "$90.000 billion",
                        "end": "2024-09-28",
                    },
                },
            },
        },
        {
            "doc_id": "sec_msft_10k_fy2024",
            "source": "sec",
            "metadata": {
                "ticker": "MSFT",
                "company": "Microsoft Corporation",
                "form": "10-K",
                "fiscal_year": 2024,
                "metrics": {
                    "revenue": {
                        "value": 200_000_000_000,
                        "formatted": "$200.000 billion",
                        "end": "2024-06-30",
                    },
                    "research_and_development": {
                        "value": 20_000_000_000,
                        "formatted": "$20.000 billion",
                        "end": "2024-06-30",
                    },
                    "net_income": {
                        "value": 80_000_000_000,
                        "formatted": "$80.000 billion",
                        "end": "2024-06-30",
                    },
                },
            },
        },
        {
            "doc_id": "rfc_9110",
            "source": "rfc",
            "metadata": {
                "rfc": 9110,
                "title": "HTTP Semantics",
                "published": "June 2022",
            },
        },
        {
            "doc_id": "pubmed_1",
            "source": "pubmed",
            "metadata": {
                "pmid": "1",
                "journal": "Journal",
                "year": "2021",
                "topic": "drug",
                "objective": "To test the drug. Secondary sentence.",
            },
        },
    ]

    samples = build_golden_dataset(documents)

    assert samples
    assert all(sample["query"] and sample["ground_truth"] for sample in samples)
    rnd_query = next(
        sample for sample in samples
        if "highest research and development" in sample["query"]
    )
    assert "Apple Inc." in rnd_query["ground_truth"]
    assert rnd_query["metadata"]["complexity"] == "multi_hop"
    assert any(sample["metadata"]["domain"] == "rfc" for sample in samples)
    assert any(sample["metadata"]["domain"] == "pubmed" for sample in samples)
