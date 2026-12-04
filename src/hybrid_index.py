"""Build and query a local Qwen3-Embedding + BM25 hybrid index."""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
QUERY_INSTRUCTION = "Given a question about Chinese listed-company reports, retrieve passages that contain evidence answering the question."


def tokenize(text: str) -> list[str]:
    """Keep Latin/numeric terms and overlapping Chinese character bigrams."""
    terms: list[str] = []
    for segment in re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z]+|\d+(?:\.\d+)?%?", text.lower()):
        if re.fullmatch(r"[\u4e00-\u9fff]+", segment):
            if len(segment) == 1:
                terms.append(segment)
            else:
                terms.extend(segment[i:i + 2] for i in range(len(segment) - 1))
        else:
            terms.append(segment)
    return terms


def load_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_noise(record: dict) -> bool:
    text = re.sub(r"\s+", "", record.get("text", ""))
    company = re.sub(r"\s+", "", record.get("company", ""))
    # Repeated running headers or the report cover by themselves are not evidence.
    if company and text in {
        company + "2026年半年度报告",
        company + "2026年半年度报告公司代码：" + str(record.get("ticker", "")),
    }:
        return True
    if re.fullmatch(r"\d{1,3}/\d{1,4}", text) or text == "目录":
        return True
    # Very short standalone headings or disclosure checkboxes add noise;
    # keep short chunks when they contain a substantive metric or table row.
    if len(text) < 80 and not re.search(r"收入|利润|费用|现金|同比|上期|本期|元|%|客户|供应商|风险|合计|股", text):
        return True
    if len(text) < 100 and re.fullmatch(r".*(?:适用|不适用|√|□).*", text) and not re.search(r"\d{2,}", text):
        return True
    return False


def build(args: argparse.Namespace) -> None:
    all_records = load_records(args.chunks)
    records = [r for r in all_records if not is_noise(r)]
    if not records:
        raise SystemExit(f"No chunks found in {args.chunks}")
    args.output.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(args.model, device=args.device)
    texts = [r["text"] for r in records]
    vectors = model.encode(texts, batch_size=args.batch_size, show_progress_bar=True,
                           normalize_embeddings=True, convert_to_numpy=True)
    np.save(args.output / "vectors.npy", vectors.astype("float32"))
    with (args.output / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (args.output / "bm25_tokens.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(tokenize(record["text"]), ensure_ascii=False) + "\n")
    config = {"model": args.model, "count": len(records), "dropped_header_noise": len(all_records) - len(records), "dimension": int(vectors.shape[1]),
              "query_instruction": QUERY_INSTRUCTION, "bm25_tokenizer": "latin-numeric + overlapping Chinese bigrams"}
    (args.output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Indexed {len(records)} chunks (removed {len(all_records)-len(records)} navigation/header/no-evidence chunks); vector dimension={vectors.shape[1]}; saved to {args.output}")


def bm25_scores(query: str, token_rows: list[list[str]]) -> np.ndarray:
    n = len(token_rows)
    lengths = np.asarray([len(tokens) for tokens in token_rows], dtype=np.float32)
    avgdl = float(lengths.mean()) if n else 0.0
    docs = [Counter(tokens) for tokens in token_rows]
    df = Counter(term for doc in docs for term in doc)
    scores = np.zeros(n, dtype=np.float32)
    k1, b = 1.5, 0.75
    for term, qtf in Counter(tokenize(query)).items():
        term_df = df.get(term, 0)
        if not term_df:
            continue
        idf = math.log(1 + (n - term_df + 0.5) / (term_df + 0.5))
        for i, doc in enumerate(docs):
            tf = doc.get(term, 0)
            if tf:
                denom = tf + k1 * (1 - b + b * lengths[i] / (avgdl or 1))
                scores[i] += idf * tf * (k1 + 1) / denom * (1 + math.log(qtf))
    return scores


def search_records(question: str, chunks: list[dict], token_rows: list[list[str]], vectors: np.ndarray,
                   model: SentenceTransformer, candidates: int = 50, top_k: int = 8,
                   company_ticker: str | None = None) -> list[dict]:
    qvec = model.encode([f"Instruct: {QUERY_INSTRUCTION}\nQuery: {question}"],
                        normalize_embeddings=True, convert_to_numpy=True)[0]
    original_indices = [i for i, r in enumerate(chunks)
                        if company_ticker is None or r.get("ticker") == company_ticker]
    if not original_indices:
        return []
    candidate_vectors = np.asarray(vectors[original_indices])
    candidate_tokens = [token_rows[i] for i in original_indices]
    dense = np.asarray(candidate_vectors @ qvec, dtype=np.float32)
    sparse = bm25_scores(question, candidate_tokens)
    dense_order = np.argsort(-dense)[:candidates]
    sparse_order = np.argsort(-sparse)[:candidates]
    # Reciprocal-rank fusion puts dense and lexical results on a comparable scale.
    fused: dict[int, float] = {}
    for order in (dense_order, sparse_order):
        for rank, idx in enumerate(order, start=1):
            fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (60 + rank)
    ranked = sorted(fused, key=fused.get, reverse=True)[:top_k]
    results = []
    for i in ranked:
        record = chunks[original_indices[i]].copy()
        # Page-level chunks may contain several numbered note headings. If the
        # query names one of them, use that matching heading for the citation.
        headings = re.findall(r"(?m)^\s*(\d{1,3}[、.][^\n]{2,36})", record.get("text", ""))
        qterms = set(tokenize(question))
        if headings:
            best = max(headings, key=lambda h: len(qterms & set(tokenize(h))))
            if qterms & set(tokenize(best)):
                record["section"] = best.strip()
        record.update({"dense_score": float(dense[i]), "bm25_score": float(sparse[i]),
                       "fusion_score": float(fused[i])})
        results.append(record)
    return results


def load_index(index_dir: Path, device: str | None = None):
    all_chunks = load_records(index_dir / "chunks.jsonl")
    all_tokens = [json.loads(line) for line in (index_dir / "bm25_tokens.jsonl").read_text(encoding="utf-8").splitlines()]
    all_vectors = np.load(index_dir / "vectors.npy", mmap_mode="r")
    keep = [i for i, record in enumerate(all_chunks) if not is_noise(record)]
    chunks = [all_chunks[i] for i in keep]
    token_rows = [all_tokens[i] for i in keep]
    vectors = all_vectors[keep]
    for record in chunks:
        if record.get("company") == record.get("ticker") == "600268":
            record["company"] = "国电南京自动化股份有限公司"
    config = json.loads((index_dir / "config.json").read_text(encoding="utf-8"))
    model = SentenceTransformer(config["model"], device=device)
    return chunks, token_rows, vectors, model


def query(args: argparse.Namespace) -> None:
    chunks, token_rows, vectors, model = load_index(args.index, args.device)
    ranked = search_records(args.question, chunks, token_rows, vectors, model, args.candidates, args.top_k)
    for rank, r in enumerate(ranked, start=1):
        print(f"\n[{rank}] {r.get('company', r.get('ticker',''))} | {r.get('section','')} | PDF第{r.get('pdf_page','?')}页")
        print(f"文件：{r.get('report_file','')}  向量分：{r['dense_score']:.3f}  BM25分：{r['bm25_score']:.3f}  融合分：{r['fusion_score']:.4f}")
        print(r["text"][:args.max_chars])


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen embedding + BM25 report search")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="create the vector and BM25 indexes")
    b.add_argument("--chunks", type=Path, default=Path("work/extracted/chunks.jsonl"))
    b.add_argument("--output", type=Path, default=Path("work/index"))
    b.add_argument("--model", default=MODEL_ID)
    b.add_argument("--batch-size", type=int, default=16)
    b.add_argument("--device", default=None, help="optional: cpu, mps, or cuda")
    b.set_defaults(func=build)
    q = sub.add_parser("query", help="search the hybrid index")
    q.add_argument("question")
    q.add_argument("--index", type=Path, default=Path("work/index"))
    q.add_argument("--candidates", type=int, default=50)
    q.add_argument("--top-k", type=int, default=8)
    q.add_argument("--max-chars", type=int, default=2400)
    q.add_argument("--device", default=None)
    q.set_defaults(func=query)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
