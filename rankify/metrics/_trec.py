import math
import os
import sys
import tempfile
from pathlib import Path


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


def evaluate_trec_run(run: str, qrel_path, *, ndcg_cuts, map_cuts, mrr_cuts, run_command):
    """Evaluate all cutoffs against one run, then clean up even if interrupted."""
    base = [sys.executable, "-m", "pyserini.eval.trec_eval", "-c", "-m"]
    results = {}
    with tempfile.TemporaryDirectory(prefix="rankify-") as directory:
        run_path = Path(directory) / "run.trec"
        # Close the file before starting the evaluator so it can reopen it on Windows.
        run_path.write_text(run, encoding="utf-8")
        paths = [os.fspath(qrel_path), os.fspath(run_path)]

        for k in ndcg_cuts:
            results[f"ndcg@{k}"] = run_command([*base, f"ndcg_cut.{k}", *paths])
        for k in map_cuts:
            results[f"map@{k}"] = run_command([*base, f"map_cut.{k}", *paths])
        for k in mrr_cuts:
            results[f"mrr@{k}"] = run_command([*base, "recip_rank", "-M", str(k), *paths])
    return results
