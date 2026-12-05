"""
evaluation.py
RAG evaluation: test dataset, retrieval metrics, LLM-judged faithfulness /
relevance / correctness, insufficient-context detection, and run history.
"""

import json
import os
import random
import re
import time
import uuid
from dataclasses import asdict
from datetime import datetime
from typing import Dict, List, Optional

import rag_engine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "eval_dataset.json")
RESULTS_DIR = os.path.join(BASE_DIR, "eval_results")

JUDGE_MODEL = os.getenv("JUDGE_MODEL", rag_engine.GROQ_MODEL)
MAX_CONTEXT_CHARS = int(os.getenv("EVAL_MAX_CONTEXT_CHARS", 6000))
FAITHFULNESS_THRESHOLD = float(os.getenv("FAITHFULNESS_THRESHOLD", 0.7))


# ---------------------------------------------------------------------------
# Test dataset (JSON file)
# ---------------------------------------------------------------------------
def load_dataset() -> List[Dict]:
    if not os.path.exists(DATASET_PATH):
        return []
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_dataset(cases: List[Dict]) -> None:
    with open(DATASET_PATH, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2, ensure_ascii=False)


def add_case(case: Dict) -> Dict:
    cases = load_dataset()
    case = {"id": uuid.uuid4().hex[:8], **case}
    cases.append(case)
    save_dataset(cases)
    return case


def delete_case(case_id: str) -> bool:
    cases = load_dataset()
    kept = [c for c in cases if c["id"] != case_id]
    if len(kept) == len(cases):
        return False
    save_dataset(kept)
    return True


def _chat_json(system: str, user: str, max_tokens: int = 500) -> Dict:
    resp = rag_engine._groq_client().chat.completions.create(
        model=JUDGE_MODEL,
        temperature=0,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    try:
        return json.loads(resp.choices[0].message.content)
    except json.JSONDecodeError:
        return {}


GENERATE_PROMPT = (
    "For each numbered passage, write ONE question answerable only from that passage, "
    "a concise expected answer, and 2-3 short evidence_keywords copied exactly from the "
    'passage. Return ONLY JSON: {"cases":[{"chunk":0,"question":"...",'
    '"expected_answer":"...","evidence_keywords":["..."]}]}'
)


def generate_cases(doc_id: str, filename: str, n: int = 5) -> List[Dict]:
    """Auto-build test cases from random chunks of an indexed document."""
    data = rag_engine.get_collection().get(where={"doc_id": doc_id}, include=["documents"])
    docs = data["documents"] or []
    if not docs:
        raise ValueError(f"'{filename}' not found.")
    picked = random.sample(docs, min(n, len(docs)))
    numbered = "\n\n".join(f"[{i}]\n{d}" for i, d in enumerate(picked))
    out = _chat_json(GENERATE_PROMPT, numbered, max_tokens=900)

    added = []
    for item in out.get("cases", []):
        try:
            chunk = picked[int(item["chunk"])]
        except (KeyError, ValueError, IndexError, TypeError):
            continue
        question = str(item.get("question", "")).strip()
        kws = [k for k in item.get("evidence_keywords", []) if isinstance(k, str) and k.lower() in chunk.lower()][:3]
        if not question or not kws:
            continue
        added.append(add_case({
            "question": question,
            "expected_answer": str(item.get("expected_answer", "")).strip(),
            "expected_sources": [filename],
            "evidence_keywords": kws,
            "answerable": True,
            "generated": True,
        }))
    return added


# ---------------------------------------------------------------------------
# Retrieval metrics (precision, recall, MRR, hit) against ground truth
# ---------------------------------------------------------------------------
def retrieval_metrics(case: Dict, retrieved: List[Dict]) -> Dict:
    exp_src = set(case.get("expected_sources") or [])
    kws = [k.lower() for k in case.get("evidence_keywords") or []]
    if not exp_src and not kws:
        return {"precision": None, "recall": None, "mrr": None, "hit": None}

    def relevant(ch: Dict) -> bool:
        if exp_src and ch["source"] not in exp_src:
            return False
        return any(k in ch["text"].lower() for k in kws) if kws else True

    flags = [relevant(c) for c in retrieved]
    precision = sum(flags) / len(flags) if flags else 0.0

    pool = " ".join(c["text"].lower() for c in retrieved if not exp_src or c["source"] in exp_src)
    if kws:
        recall = sum(k in pool for k in kws) / len(kws)
    else:
        recall = len(exp_src & {c["source"] for c in retrieved}) / len(exp_src)

    mrr = next((1 / (i + 1) for i, f in enumerate(flags) if f), 0.0)
    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "mrr": round(mrr, 3),
        "hit": 1.0 if any(flags) else 0.0,
    }


# ---------------------------------------------------------------------------
# LLM judge: faithfulness, relevance, correctness, context sufficiency
# ---------------------------------------------------------------------------
JUDGE_PROMPT = (
    "You are a strict evaluator of a RAG system. Return ONLY JSON with keys: "
    '"faithfulness" (0-1, fraction of the answer\'s factual claims directly supported by '
    "the context; 1 if the answer only says the information was not found), "
    '"unsupported_claims" (list of short strings, claims NOT supported by the context), '
    '"relevance" (0-1, how directly the answer addresses the question), '
    '"correctness" (0-1 agreement with the reference answer, or null if none is given), '
    '"context_sufficient" (boolean, whether the context contains enough information '
    "to answer the question)."
)


def _score(x) -> Optional[float]:
    try:
        return round(min(1.0, max(0.0, float(x))), 3)
    except (TypeError, ValueError):
        return None


def judge(question: str, answer: str, context: str, reference: Optional[str] = None) -> Dict:
    user = f"Question:\n{question}\n\nContext:\n{context[:MAX_CONTEXT_CHARS]}\n\nAnswer:\n{answer}"
    if reference:
        user += f"\n\nReference answer:\n{reference}"
    data = _chat_json(JUDGE_PROMPT, user)
    claims = data.get("unsupported_claims")
    return {
        "faithfulness": _score(data.get("faithfulness")),
        "relevance": _score(data.get("relevance")),
        "correctness": _score(data.get("correctness")) if reference else None,
        "context_sufficient": bool(data["context_sufficient"]) if "context_sufficient" in data else None,
        "unsupported_claims": [str(c)[:200] for c in claims][:5] if isinstance(claims, list) else [],
    }


def verify_answer(question: str, answer: str, context: str) -> Dict:
    """Runtime hallucination check for a single answer (used by /ask?verify)."""
    j = judge(question, answer, context)
    f = j["faithfulness"]
    return {
        "faithfulness": f,
        "unsupported_claims": j["unsupported_claims"],
        "context_sufficient": j["context_sufficient"],
        "hallucination_detected": f is not None and f < FAITHFULNESS_THRESHOLD,
    }


# ---------------------------------------------------------------------------
# Evaluation runs
# ---------------------------------------------------------------------------
def _avg(vals: List[Optional[float]]) -> Optional[float]:
    v = [x for x in vals if x is not None]
    return round(sum(v) / len(v), 4) if v else None


def _summarize(results: List[Dict]) -> Dict:
    ok = [r for r in results if "error" not in r]
    judged = [r["judge"] for r in ok if r.get("judge")]
    flagged = [j for j in judged if j["faithfulness"] is not None]
    return {
        "cases": len(results),
        "errors": len(results) - len(ok),
        "precision": _avg([r["retrieval"]["precision"] for r in ok]),
        "recall": _avg([r["retrieval"]["recall"] for r in ok]),
        "mrr": _avg([r["retrieval"]["mrr"] for r in ok]),
        "hit_rate": _avg([r["retrieval"]["hit"] for r in ok]),
        "faithfulness": _avg([j["faithfulness"] for j in judged]),
        "relevance": _avg([j["relevance"] for j in judged]),
        "correctness": _avg([j["correctness"] for j in judged]),
        "hallucination_rate": (
            round(sum(j["faithfulness"] < FAITHFULNESS_THRESHOLD for j in flagged) / len(flagged), 4)
            if flagged else None
        ),
        "insufficient_detection_accuracy": _avg(
            [1.0 if r["insufficient_correct"] else 0.0 for r in ok]
        ),
    }


def run_evaluation(
    params: rag_engine.RetrievalParams,
    use_judge: bool = True,
    case_ids: Optional[List[str]] = None,
    delay: float = 2.0,
) -> Dict:
    cases = load_dataset()
    if case_ids:
        cases = [c for c in cases if c["id"] in case_ids]
    if not cases:
        raise ValueError("Test dataset is empty. Add or generate test cases first.")

    results = []
    for case in cases:
        try:
            out = rag_engine.query_documents(case["question"], params)
            answerable = case.get("answerable", True)
            row = {
                "id": case["id"],
                "question": case["question"],
                "expected_answer": case.get("expected_answer", ""),
                "answerable": answerable,
                "answer": out["answer"],
                "sources": out["sources"],
                "confidence": out["confidence"],
                "retrieval": retrieval_metrics(case, out["retrieved"]),
            }
            judged = None
            if use_judge and out["context"]:
                judged = judge(case["question"], out["answer"], out["context"],
                               case.get("expected_answer") or None)
                row["judge"] = judged
            predicted_insufficient = (not out["context_sufficient"]) or (
                judged is not None and judged["context_sufficient"] is False
            )
            row["insufficient_correct"] = predicted_insufficient == (not answerable)
        except Exception as e:
            row = {"id": case["id"], "question": case["question"], "error": str(e)}
        results.append(row)
        if delay:
            time.sleep(delay)

    now = datetime.now()
    report = {
        "run_id": now.strftime("%Y%m%d-%H%M%S"),
        "created_at": now.isoformat(timespec="seconds"),
        "params": asdict(params),
        "use_judge": use_judge,
        "summary": _summarize(results),
        "results": results,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"{report['run_id']}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def list_runs() -> List[Dict]:
    if not os.path.isdir(RESULTS_DIR):
        return []
    runs = []
    for name in sorted(os.listdir(RESULTS_DIR), reverse=True):
        if name.endswith(".json"):
            with open(os.path.join(RESULTS_DIR, name), "r", encoding="utf-8") as f:
                r = json.load(f)
            runs.append({k: r[k] for k in ("run_id", "created_at", "params", "summary")})
    return runs


def get_run(run_id: str) -> Optional[Dict]:
    if not re.fullmatch(r"[\w-]+", run_id):  # block path traversal
        return None
    path = os.path.join(RESULTS_DIR, f"{run_id}.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)