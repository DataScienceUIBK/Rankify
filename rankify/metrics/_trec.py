def trec_scores(contexts, *, reordered):
    """Keep distinct retrieval scores or encode the desired order for trec_eval."""
    n = len(contexts)
    if reordered:
        return range(n, 0, -1)

    scores = [getattr(ctx, "score", None) for ctx in contexts]
    if any(score is None for score in scores):
        return range(n, 0, -1)

    numeric = [float(score) for score in scores]
    if len(set(numeric)) == n:
        return scores

    # trec_eval ignores the rank column and breaks ties by document ID.
    # A stable sort preserves input order within ties, even for unsorted runs.
    order = sorted(range(n), key=numeric.__getitem__, reverse=True)
    ranks = [0] * n
    for offset, index in enumerate(order):
        ranks[index] = n - offset
    return ranks
