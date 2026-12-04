"""Run the ten question set and save all retrieved chunks for human grading."""
import argparse
import csv
import json
from pathlib import Path

from hybrid_index import load_index, search_records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=Path("evaluation/questions.csv"))
    parser.add_argument("--index", type=Path, default=Path("work/index"))
    parser.add_argument("--output", type=Path, default=Path("evaluation/results.csv"))
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args()

    chunks, tokens, vectors, model = load_index(args.index)
    with args.questions.open(encoding="utf-8-sig", newline="") as qfile:
        questions = list(csv.DictReader(qfile))
    rows = []
    tickers = sorted({r.get("ticker") for r in chunks if r.get("ticker")})
    for q in questions:
        question = q["question"]
        if q["question_type"].startswith("跨公司"):
            hits = []
            for ticker in tickers:
                hits.extend(search_records(question, chunks, tokens, vectors, model,
                                           candidates=20, top_k=1, company_ticker=ticker))
        else:
            hits = search_records(question, chunks, tokens, vectors, model,
                                  candidates=50, top_k=args.top_k)
        ids, sources, excerpts = [], [], []
        for rank, hit in enumerate(hits, start=1):
            ids.append(f"{rank}:{hit['id']} (dense={hit['dense_score']:.3f}, BM25={hit['bm25_score']:.3f}, RRF={hit['fusion_score']:.4f})")
            sources.append(f"{hit.get('company')}｜{hit.get('section')}｜PDF第{hit.get('pdf_page')}页｜{hit.get('report_file')}")
            excerpts.append(f"[{rank}] {hit.get('company')}｜{hit.get('section')}｜PDF第{hit.get('pdf_page')}页\n{hit['text'][:1500]}")
        rows.append({
            "question_id": q["question_id"], "question_type": q["question_type"],
            "question": question, "reference_answer": q.get("reference_answer", ""),
            "system_answer": "证据模式：请依据召回原文作答；本次批处理未调用生成模型。\n\n" + "\n\n".join(excerpts),
            "retrieved_chunk_ids": "\n".join(ids), "retrieved_sources": "\n".join(sources),
            "answer_correct": "待核对", "citation_correct": "待核对",
            "error_category": "待核对", "error_analysis": "将系统证据与参考答案、报告原页逐题对照后填写。",
        })
        print(f"{q['question_id']}: retrieved {len(hits)} chunks")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved evaluation evidence to {args.output}; complete the three grading columns after checking evidence.")


if __name__ == "__main__":
    main()
