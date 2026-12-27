import math
import tempfile


def trec_scores(contexts, *, reordered):
    """Keep distinct retrieval scores or encode the desired order for trec_eval."""
    n = len(contexts)
    if reordered:
        return range(n, 0, -1)

    scores = [getattr(ctx, "score", None) for ctx in contexts]
    numeric = [float(score) for score in scores if score is not None]
    if any(math.isnan(score) for score in numeric):
        raise ValueError("TREC retrieval scores cannot be NaN")
    if len(numeric) != n:
        return range(n, 0, -1)

    if len(set(numeric)) == n:
        return scores

    # trec_eval ignores the rank column and breaks ties by document ID.
    # A stable sort preserves input order within ties, even for unsorted runs.
    order = sorted(range(n), key=numeric.__getitem__, reverse=True)
    ranks = [0] * n
    for offset, index in enumerate(order):
        ranks[index] = n - offset
    return ranks


def write_trec_run(run: str) -> str:
    """Create the temporary run file only after all scores have been validated."""
    with tempfile.NamedTemporaryFile(delete=False, mode="w") as trec_file:
        trec_file.write(run)
        return trec_file.name
