# rankify/metrics/retriever_metrics.py
from itertools import islice
from typing import Dict, List, Optional
import warnings
import sys

from ._trec import trec_scores, write_trec_run
from ._validation import validated_inputs


class RetrieverMetrics:
    """
    Retrieval-side metrics:
      - Your Top@K accuracy (bm25 vs reranked)
      - TREC (NDCG/MAP/MRR) via pyserini.trec_eval (kept)
      - RAGAS: Context Precision / Context Recall (+ Entities Recall optional)
    """
    QREL_MAPPING = {  # kept from your Metrics
        'dl19': 'dl19-passage', 'dl20': 'dl20-passage', 'covid': 'beir-v1.0.0-trec-covid-test',
        'arguana': 'beir-v1.0.0-arguana-test', 'touche': 'beir-v1.0.0-webis-touche2020-test',
        'news': 'beir-v1.0.0-trec-news-test', 'scifact': 'beir-v1.0.0-scifact-test',
        'fiqa': 'beir-v1.0.0-fiqa-test', 'scidocs': 'beir-v1.0.0-scidocs-test', 'nfc': 'beir-v1.0.0-nfcorpus-test',
        'quora': 'beir-v1.0.0-quora-test', 'dbpedia': 'beir-v1.0.0-dbpedia-entity-test', 'fever': 'beir-v1.0.0-fever-test',
        'robust04': 'beir-v1.0.0-robust04-test', 'signal': 'beir-v1.0.0-signal1m-test',
    }

    def __init__(self, documents):
        self.documents = documents

    # ---------- Top-K ----------
    def top_k_accuracy(self, k: int, use_reordered: bool = False) -> float:
        return self.topk_many([k], use_reordered)[f"top_{k}"]

    def topk_many(self, ks=(1, 5, 10, 20, 50, 100), use_reordered: bool = False) -> Dict[str, float]:
        """Score all cutoffs in one pass, including for a stream of documents."""
        hits = dict.fromkeys(ks, 0)
        if not hits:
            return {}

        # A negative slice end depends on the length of each context list.
        limit = max(hits) if min(hits) >= 0 else None
        total = 0
        for document in self.documents:
            total += 1
            reordered = getattr(document, "reorder_contexts", None) if use_reordered else None
            contexts = reordered or document.contexts or []
            for rank, context in enumerate(islice(contexts, limit), start=1):
                if getattr(context, "has_answer", False):
                    # The first relevant context determines every hit for this query.
                    for k in hits:
                        if rank <= (k if k >= 0 else len(contexts) + k):
                            hits[k] += 1
                    break

        return {f"top_{k}": (count / total) * 100 if total else 0.0 for k, count in hits.items()}

    # ---------- TREC (kept from your Metrics) ----------
    def _generate_trec(self, use_reordered=False) -> str:
        name = "rankify" if use_reordered else "bm25"
        rows = []
        for doc in self.documents:
            reordered = getattr(doc, "reorder_contexts", None) if use_reordered else None
            contexts = reordered or doc.contexts or []
            scores = trec_scores(contexts, reordered=bool(reordered))
            for rank, ctx in enumerate(contexts):
                score = scores[rank]
                rows.append(f"{doc.id} Q0 {ctx.id} {rank + 1} {score} {name}")
        return "\n".join(rows)

    def trec_eval(self, ndcg_cuts=[10], map_cuts=[100], mrr_cuts=[10], qrel='dl19', use_reordered=False) -> Dict[str, float]:
        import os
        import subprocess
        if os.path.exists(qrel):
            qrel_path = qrel
        elif qrel in self.QREL_MAPPING:
            qrel_path = self.QREL_MAPPING[qrel]
        else:
            raise ValueError(f"Invalid qrel: {qrel}")

        trec_file_path = write_trec_run(self._generate_trec(use_reordered))

        def run(cmd):
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, check=True)
                lines = out.stdout.strip().splitlines()
                if not lines: return 0.0
                last = lines[-1].split()
                return float(last[2]) if len(last) >= 3 else 0.0
            except Exception as e:
                warnings.warn(f"TREC eval failed: {e}")
                return 0.0

        base = [sys.executable, "-m", "pyserini.eval.trec_eval", "-c", "-m"]
        results = {}
        for k in ndcg_cuts:
            results[f"ndcg@{k}"] = run([*base, f"ndcg_cut.{k}", os.fspath(qrel_path), trec_file_path])
        for k in map_cuts:
            results[f"map@{k}"] = run([*base, f"map_cut.{k}", os.fspath(qrel_path), trec_file_path])
        for k in mrr_cuts:
            results[f"mrr@{k}"] = run([*base, "recip_rank", "-M", str(k), os.fspath(qrel_path), trec_file_path])

        os.remove(trec_file_path)
        return results

    # ---------- RAGAS (retriever) ----------
    def ragas_retriever(self, predictions: List[str], judge_models, use_reordered_contexts: bool = True,
                        with_entities: bool = False) -> Dict[str, float]:
        """
        Context Precision / Recall (optionally Context Entities Recall).
        """
        documents, predictions = validated_inputs(self.documents, predictions)
        try:
            from ragas.metrics import LLMContextPrecisionWithReference, LLMContextRecall, ContextEntityRecall
            from ragas import evaluate
            from .ragas_bridge import build_ragas_dataset
            ds = build_ragas_dataset(documents, predictions, use_reordered=use_reordered_contexts)
            llm, embeddings = judge_models.build()

            precision = LLMContextPrecisionWithReference(llm=llm)
            recall = LLMContextRecall(llm=llm)
            metrics = [precision, recall]
            entities = None
            if with_entities:
                entities = ContextEntityRecall(llm=llm)
                metrics.append(entities)

            res = evaluate(ds, metrics=metrics, llm=llm, embeddings=embeddings)
            df = res.to_pandas()

            def mean_of(metric):
                return float(df[metric.name].mean()) if metric.name in df.columns else 0.0

            out = {
                "ragas_context_precision": mean_of(precision),
                "ragas_context_recall": mean_of(recall),
            }
            if entities is not None and entities.name in df.columns:
                out["ragas_context_entities_recall"] = mean_of(entities)
            return out
        except Exception as e:
            warnings.warn(f"RAGAS retriever metrics failed: {e}")
            return {"ragas_context_precision": 0.0, "ragas_context_recall": 0.0}

    # ---------- one-call ----------
    def all(self, predictions: List[str], judge_models=None, use_reordered_contexts: bool = True) -> Dict[str, float]:
        out = {}
        out.update(self.topk_many(use_reordered=use_reordered_contexts))
        # TREC left optional—often needs qrels path
        if judge_models:
            out.update(self.ragas_retriever(predictions, judge_models, use_reordered_contexts))
        return out
