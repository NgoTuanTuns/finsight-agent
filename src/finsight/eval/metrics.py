from openai import OpenAI


def recall_at_k(retrieved: list[dict], gold_evidence: list[dict], k: int = 5) -> float:
    gold_pages = {(e["doc_name"], e["evidence_page_num"]) for e in gold_evidence}
    pred_pages = {(c["doc_name"], c["page"]) for c in retrieved[:k]}
    if not gold_pages:
        return 0.0
    return len(gold_pages & pred_pages) / len(gold_pages)


def mrr_at_k(retrieved: list[dict], gold_evidence: list[dict], k: int = 5) -> float:
    gold_pages = {(e["doc_name"], e["evidence_page_num"]) for e in gold_evidence}
    for rank, chunk in enumerate(retrieved[:k], start=1):
        if (chunk["doc_name"], chunk["page"]) in gold_pages:
            return 1.0 / rank

    return 0.0


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = round((p / 100.0) * (len(sorted_vals) - 1))
    return sorted_vals[idx]


def judge_answer_llm(
    client: OpenAI, model: str, question: str, gold_answer: str, pred_answer: str
) -> bool:
    SYSTEM_PROMPT = """You are a strict financial evaluator. Compare the Predicted Answer with the Ground Truth Answer. 
    Reply with ONLY one word: CORRECT if the predicted answer matches the factual conclusion and numbers 
    (within 2% rounding tolerance), otherwise INCORRECT."""
    user_prompt = f"Question:\n{question}\n\nPredicted answer: {pred_answer}\n\nGround Truth Answer: {gold_answer}"
    resp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        max_tokens=16,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    verdict = (resp.choices[0].message.content or "").strip()
    return verdict.upper().startswith("CORRECT")
