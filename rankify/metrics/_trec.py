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


def _is_missing_id(value):
    # Document.__init__ stringifies a missing id to the string "None", while a
    # Context keeps it as None; both mean the id was never set (see _dpr_entry).
    return value is None or value == "None"


def _question_part(doc):
    # Name the document by its question text so it is easy to find, the way
    # _dpr_entry reads it (doc.question.question); duck-typed documents may
    # expose a plain string or nothing at all.
    question = getattr(doc, "question", None)
    text = getattr(question, "question", None)
    if text is None and isinstance(question, str):
        text = question
    if text is None:
        return ""
    text = str(text)
    if len(text) > 80:
        text = text[:77] + "..."
    return f" (question: {text!r})"


def validate_trec_ids(documents, *, use_reordered=False):
    """Fail loudly instead of exporting a run keyed by the shared id "None".

    trec_eval keys a run by query id, so every document without an id would be
    merged into one fake query named None, and every context without an id
    into one fake document. Raise for the first offending id, naming the
    document by position and question, the same way trec_scores raises for
    NaN scores.
    """
    for position, doc in enumerate(documents):
        reordered = getattr(doc, "reorder_contexts", None) if use_reordered else None
        contexts = reordered or getattr(doc, "contexts", None) or []
        if not contexts:
            continue
        doc_id = getattr(doc, "id", None)
        if _is_missing_id(doc_id):
            raise ValueError(
                f"TREC export requires a document id, but the document at position "
                f"{position}{_question_part(doc)} has id {doc_id!r}; without one "
                f"it would be exported under the shared query id 'None'"
            )
        for context_position, context in enumerate(contexts):
            context_id = getattr(context, "id", None)
            if _is_missing_id(context_id):
                raise ValueError(
                    f"TREC export requires a context id, but the context at "
                    f"position {context_position} of the document at position "
                    f"{position}{_question_part(doc)} has id {context_id!r}; "
                    f"without one it would be exported under the shared doc "
                    f"id 'None'"
                )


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
