import json

from openai import OpenAI
from tqdm import tqdm

from finsight.config import load_config
from finsight.eval.metrics import judge_answer_llm, mrr_at_k, percentile, recall_at_k
from finsight.rag import NaiveRAG


def run_evaluation(
    config_path: str = "configs/naive_rag.yaml",
    limit: int | None = None,
    judge_model: str = "qwen2.5:3b",
):
    cfg = load_config(config_path)

    with open(cfg.paths.eval, "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]

    if limit is not None:
        dataset = dataset[:limit]
    rag = NaiveRAG(cfg)
    judge_client = OpenAI(base_url=cfg.llm.base_url, api_key=cfg.llm.api_key)
    details: list[dict] = []
    for item in tqdm(dataset, desc="Evaluating"):
        res = rag.query(item["question"])
        r5 = recall_at_k(res.retrieved_chunks, item["evidence"], k=5)
        mrr = mrr_at_k(res.retrieved_chunks, item["evidence"], k=5)
        correct = judge_answer_llm(
            judge_client, judge_model, item["question"], item["answer"], res.answer
        )
        total_s = (res.retrieve_ms + res.llm_ms) / 1000.0
        details.append(
            {
                "financebench_id": item["financebench_id"],
                "question": item["question"],
                "gold_answer": item["answer"],
                "predict": res.answer,
                "recall_at_5": r5,
                "mrr": mrr,
                "correct": correct,
                "total_s": total_s,
                "gold_pages": [
                    [e["doc_name"], e["evidence_page_num"]] for e in item["evidence"]
                ],
                "retrieved_pages": [
                    [c["doc_name"], c["page"]] for c in res.retrieved_chunks
                ],
            }
        )

    details_json = json.dumps(details, indent=4)
    with open("data/eval/results_naive_rag.json", "w", encoding="utf-8") as file:
        file.write(details_json)

    n = len(details)
    avg_r5 = sum(d["recall_at_5"] for d in details) / n * 100
    avg_mrr = sum(d["mrr"] for d in details) / n
    avg_acc = sum(d["correct"] for d in details) / n * 100
    latencies = [d["total_s"] for d in details]
    p50 = percentile(latencies, 50)
    p95 = percentile(latencies, 95)

    print("\n| Config | Recall@5 | MRR | Answer Accuracy | p50 / p95 Latency |")
    print("|---|---|---|---|---|")
    print(
        f"| {cfg.experiment_name} | {avg_r5:.1f}% | {avg_mrr:.3f} | {avg_acc:.1f}% | {p50:.2f}s / {p95:.2f}s |"
    )


if __name__ == "__main__":
    run_evaluation(limit=None)
