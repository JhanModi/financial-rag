from filings_rag import ui


def excerpts():
    label = "Microsoft (MSFT) 10-K, fiscal year 2025, Item {}"
    return [
        ui.Excerpt(1, label.format(7), "Revenue was <b>$281,724</b>", True),
        ui.Excerpt(2, label.format(8), "Other text", False),
    ]


def test_the_answer_is_escaped_and_keeps_its_dollar_signs():
    out = ui.answer_html("Revenue was $281,724 million, up from $245,122 million <script>")
    assert "$281,724" in out and "$245,122" in out
    assert "<script>" not in out and "&lt;script&gt;" in out


def test_citation_markers_become_chips():
    out = ui.answer_html("It was $10 million [2] and [1, 3].")
    assert out.count('class="cite"') == 3
    assert ">2</span>" in out and ">1</span>" in out and ">3</span>" in out


def test_bullets_and_bold_are_rendered():
    out = ui.answer_html("Main risks:\n- **Supply** chain\n- Export controls [1]\n\nThat's all.")
    assert "<ul><li><strong>Supply</strong> chain</li><li>Export controls" in out
    assert out.endswith("<p>That's all.</p>")


def test_sources_list_only_the_cited_excerpts_but_show_them_all():
    out = ui.sources_html(excerpts())
    sources, all_excerpts = out.split('<div class="excerpts">')
    assert "Item 7" in sources and "Item 8" not in sources
    assert "All 2 excerpts" in all_excerpts and "Item 8" in all_excerpts
    assert "&lt;b&gt;$281,724&lt;/b&gt;" in all_excerpts  # filing text is escaped too


def test_the_trace_says_how_many_citations_were_checked():
    out = ui.result_html(
        "What was Microsoft's revenue?", "It was $281,724 million [1].", False, excerpts(),
        passages=3211, model="openai/gpt-oss-20b", retrieval_s=1.4, generation_s=0.5,
        tokens_in=2491, tokens_out=80,
    )  # fmt: skip
    assert "Searched 3,211 passages" in out and "kept the best 2" in out
    assert "1 citation checked" in out and "gpt-oss-20b" in out
    assert 'class="answer"' in out and "Not in the filings" not in out


def test_a_refusal_is_shown_as_one():
    out = ui.result_html(
        "What was Tesla's revenue?", "The excerpts don't say.", True, [],
        passages=3211, model="m", retrieval_s=1.0, generation_s=0.4, tokens_in=1, tokens_out=1,
        dropped=1,
    )  # fmt: skip
    assert 'class="answer refused"' in out and "Not in the filings" in out
    assert "said so instead of guessing" in out and "Dropped 1 citation" in out


def test_the_page_sections_link_up():
    page = ui.top() + ui.evidence() + ui.results(50) + ui.how() + ui.closing("m", 49, 50)
    for anchor in ("ask", "evidence", "results", "how"):
        assert f'href="#{anchor}"' in page and f'id="{anchor}"' in page
    assert "49 of 50 questions left today" in page
    assert ui.CSS_PATH.exists() and ui.css().startswith("<style>")


def test_pictures_go_in_as_data_urls_because_st_html_strips_svg():
    page = ui.top() + ui.evidence()
    assert "<svg" not in page
    assert page.count("url('data:image/svg+xml,%3Csvg") == 2  # the hero's lines, the shield
