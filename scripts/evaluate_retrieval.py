"""Run the authored, synthetic retrieval regression benchmark.

Usage: python scripts/evaluate_retrieval.py --output-dir reports
The corpus and questions are co-authored fixtures, not an independent benchmark.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.retrieval import Retriever


def evaluate(retriever: Retriever, query_rows: list[dict]) -> dict:
    """Return fully inspectable metrics; no tuning or automatic target chasing."""
    summary, details = {}, {}
    positive = [q for q in query_rows if q.get("relevant_ids")]
    negative = [q for q in query_rows if not q.get("relevant_ids")]
    for mode in Retriever.MODES:
        records, recalls, reciprocal_ranks, latencies = [], [], [], []
        rejected_negative, accepted_positive = 0, 0
        for item in query_rows:
            started = perf_counter()
            hits = retriever.search(item["query"], mode=mode, top_k=3)
            elapsed = (perf_counter() - started) * 1000
            latencies.append(elapsed)
            expected = set(item.get("relevant_ids", []))
            found_ids = [h["id"] for h in hits]
            recall = len(expected & set(found_ids)) / len(expected) if expected else None
            rank = next((i + 1 for i, doc_id in enumerate(found_ids) if doc_id in expected), None)
            rr = 1 / rank if rank else 0
            evidence = retriever.relevance(item["query"], hits)
            # Fixed conservative demo threshold; deliberately not tuned in this script.
            rejected = evidence < .16
            if expected:
                recalls.append(recall)
                reciprocal_ranks.append(rr)
                accepted_positive += not rejected
            else:
                rejected_negative += rejected
            records.append({
                "id": item["id"], "query": item["query"], "kind": item.get("kind"),
                "relevant_ids": sorted(expected), "retrieved_ids": found_ids,
                "recall_at_3": recall, "reciprocal_rank_at_3": rr if expected else None,
                "evidence_indicator": round(evidence, 6), "low_evidence_gate": rejected,
                "latency_ms": round(elapsed, 3),
            })
        summary[mode] = {
            "answerable_queries": len(positive), "unsupported_or_ambiguous_queries": len(negative),
            "recall_at_3": round(float(np.mean(recalls)), 6) if recalls else 0,
            "mrr_at_3": round(float(np.mean(reciprocal_ranks)), 6) if reciprocal_ranks else 0,
            "mean_latency_ms": round(float(np.mean(latencies)), 3) if latencies else 0,
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3) if latencies else 0,
            "low_evidence_gate_threshold": .16,
            "negative_gate_rejection_rate": round(rejected_negative / len(negative), 6) if negative else None,
            "positive_gate_acceptance_rate": round(accepted_positive / len(positive), 6) if positive else None,
        }
        details[mode] = records
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "backend": retriever.backend,
        "document_count": len(retriever.documents),
        "query_count": len(query_rows),
        "summary": summary,
        "methodology": {
            "dataset": "authored synthetic regression fixtures; corpus and questions share an author",
            "top_k": 3,
            "vector": "Character TF-IDF + truncated SVD/LSA cosine; not pretrained semantic embeddings",
            "hybrid": "Vector + BM25; reciprocal rank fusion with k=60",
            "hybrid_rerank": "Hybrid + fixed lexical/title coverage heuristic; not a neural cross encoder",
            "timing": "Single-process local search only; excludes index creation, LLM generation and network",
            "metrics": "Recall@3 and MRR@3 use answerable queries only; negatives evaluated separately",
            "evidence_gate": "Fixed .16 heuristic, not a calibrated probability or production refusal policy",
            "limitations": [
                "This is a small co-authored regression set, not held-out real-user traffic.",
                "No generalization or business impact is established.",
                "Latency depends on hardware, warmup and concurrent load.",
                "Improvement is not guaranteed; all observed metrics are reported without cherry-picking.",
            ],
        },
        "details": details,
    }


def write_report(report: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "retrieval-evaluation.json"
    markdown_path = output_dir / "retrieval-evaluation.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# 检索回归评测", "",
        f"生成时间（UTC）：{report['generated_at']}", "",
        f"知识片段：{report['document_count']}；问题：{report['query_count']}；后端：`{report['backend']}`。", "",
        "该数据集与知识库均为手写合成演示材料，存在同作者和词汇重合偏差；不是独立外部盲测，不能外推真实用户准确率。", "",
        "| 方案 | 可回答样本 | Recall@3 | MRR@3 | 平均检索 ms | P95检索 ms | 无依据/含糊问题低证据拦截率 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, row in report["summary"].items():
        rejection = row["negative_gate_rejection_rate"]
        lines.append(f"| {mode} | {row['answerable_queries']} | {row['recall_at_3']:.3f} | "
                     f"{row['mrr_at_3']:.3f} | {row['mean_latency_ms']:.2f} | "
                     f"{row['p95_latency_ms']:.2f} | {rejection:.3f} |")
    lines += [
        "", "## 口径与限制", "",
        "- vector：字符TF-IDF后进行截断SVD（LSA）并计算余弦；不是预训练语义向量。",
        "- hybrid：在同一候选集合上融合BM25与向量排序，RRF常数为60。",
        "- hybrid_rerank：固定词面覆盖与标题覆盖启发式；不是BGE或其他神经重排模型。",
        "- Recall@3、MRR@3只统计有标注证据的可回答问题；其余问题单独统计。",
        "- 低证据门控使用固定0.16启发式，不等于经过校准的可信概率，也不保证识别所有越界问题。",
        "- 耗时只含本地检索，不含构建索引、LLM、工单工具和网络请求。",
        "- 本脚本不自动调参。如用这些问题手动调参，需新增独立问题集再进行最终报告。",
        "- 不预设重排一定提升；应检查完整JSON中的逐问题结果与失败案例。", "",
        "## 复现", "", "```powershell", "python scripts/evaluate_retrieval.py --output-dir reports", "```", "",
        "完整逐题结果、引用ID和延迟在同目录的 `retrieval-evaluation.json`。", "",
    ]
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, markdown_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--knowledge", type=Path, default=ROOT / "data" / "knowledge.json")
    parser.add_argument("--queries", type=Path, default=ROOT / "data" / "eval_queries.json")
    args = parser.parse_args()
    documents = json.loads(args.knowledge.read_text(encoding="utf-8"))
    payload = json.loads(args.queries.read_text(encoding="utf-8"))
    query_rows = payload["queries"] if isinstance(payload, dict) else payload
    report = evaluate(Retriever(documents), query_rows)
    report["dataset_metadata"] = payload.get("metadata", {}) if isinstance(payload, dict) else {}
    paths = write_report(report, args.output_dir)
    print(json.dumps({"summary": report["summary"], "reports": [str(p) for p in paths]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
