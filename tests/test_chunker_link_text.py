import pytest

from rankify.tools.websearch.context.chunker import Chunker


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "The capital of [France](https://en.wikipedia.org/wiki/France) is "
            "[Paris](https://en.wikipedia.org/wiki/Paris).",
            "The capital of France is Paris.",
        ),
        ("See [the guide](/docs/guide) for details.", "See the guide for details."),
        (
            'Read the <a href="https://docs.python.org/3/">Python documentation</a> for details.',
            "Read the Python documentation for details.",
        ),
        ("![Map of Paris](https://example.com/map.png)", "Map of Paris"),
        ("Visit [https://example.com](https://example.com) today.", "Visit today."),
        ("Visit https://example.com or www.example.org today.", "Visit or today."),
        ("Use [the folder](/docs) and keep C:\\data.", "Use the folder and keep C:\\data."),
    ],
)
def test_split_text_keeps_visible_link_text(text, expected):
    chunker = Chunker()
    assert chunker.split_text(text) == [expected]
    assert chunker.split_texts([text]) == [[expected]]
