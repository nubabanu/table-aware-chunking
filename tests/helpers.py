"""A hand-made page whose token counts are easy to follow with WordTokenizer (one token per word or mark)."""

from tachunk.document import page_from_finqa


def words(prefix: str, count: int) -> str:
    return " ".join(f"{prefix}{i}" for i in range(count))


def sample_page(pre=(6, 9, 4, 12), rows=8, post=(7, 5), columns=3, page_id="R/2020/page_1.pdf"):
    """Sentences of the given word counts (plus a final "." each) and a table of `rows` rows under a header."""
    pre_text = [words(f"a{n}w", size) + " ." for n, size in enumerate(pre)]
    post_text = [words(f"b{n}w", size) + " ." for n, size in enumerate(post)]
    header = ["item"] + [f"y{c}" for c in range(columns - 1)]
    table = [header] + [[f"row{r}"] + [f"{r}{c}" for c in range(columns - 1)] for r in range(rows)]
    return page_from_finqa(page_id, pre_text, table, post_text)
