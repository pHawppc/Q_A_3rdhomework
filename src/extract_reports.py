#!/usr/bin/env python3
"""Extract report PDFs into page-aware JSONL chunks; tables are emitted as Markdown."""
import argparse
import json
import re
from pathlib import Path

import fitz


def table_markdown(table):
    rows = [[str(cell or "").replace("\n", " ").strip() for cell in row] for row in table.extract()]
    if not rows:
        return ""
    width = max(map(len, rows))
    rows = [row + [""] * (width - len(row)) for row in rows]
    header = rows[0]
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * width) + " |"]
    out.extend("| " + " | ".join(row) + " |" for row in rows[1:])
    return "\n".join(out)


def heading_candidates(text):
    for line in text.splitlines():
        s = re.sub(r"\s+", " ", line).strip()
        if 2 <= len(s) <= 64 and (
            re.match(r"^(第[一二三四五六七八九十百\d]+[章节部分])", s)
            or re.match(r"^[一二三四五六七八九十]+[、.]", s)
            or re.match(r"^\d+[、.]\s*[^\d]", s)
        ):
            yield s


def split_text(text, limit=1800):
    """Split on headings first, then on paragraph/character limits."""
    chunks, cur = [], ""
    for line in text.splitlines():
        line = line.rstrip()
        if not line.strip():
            if cur and not cur.endswith("\n\n"):
                cur += "\n\n"
            continue
        # Only numeric note titles and chapter titles force a boundary.
        # Chinese subheadings are common inside prose and caused over-splitting.
        is_heading = bool(
            re.match(r"^第[一二三四五六七八九十百\d]+[章节部分]", line.strip())
            or re.match(
                r"^\d{1,3}[、.](?:研发费用|财务费用|管理费用|销售费用|营业收入|营业成本|应收账款|应收款项|存货|货币资金|现金流量|经营活动|投资活动|筹资活动|主要客户|主要供应商|关联方|主营业务|所得税费用|资产减值|信用减值)",
                line.strip(),
            )
        )
        if is_heading and cur.strip():
            chunks.append(cur.strip())
            cur = ""
        if cur and len(cur) + len(line) + 1 > limit:
            chunks.append(cur.strip())
            cur = ""
        if len(line) > limit:
            if cur.strip():
                chunks.append(cur.strip())
                cur = ""
            for start in range(0, len(line), limit):
                chunks.append(line[start:start + limit])
        else:
            cur = (cur + "\n" + line).strip()
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--chunk-chars", type=int, default=1800)
    args = ap.parse_args()
    pdfs = sorted(args.input_dir.glob("*.pdf"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.output.open("w", encoding="utf-8") as out:
        for pdf in pdfs:
            doc = fitz.open(pdf)
            ticker = pdf.name.split("_")[0]
            company = ticker
            if len(doc):
                for page_no in range(min(5, len(doc))):
                    title_page = doc[page_no]
                    for line in title_page.get_text("text").splitlines():
                        line = line.strip()
                        match = re.search(r"^(.+?(?:股份有限公司|有限责任公司|有限公司))", line)
                        if match:
                            company = match.group(1).strip()
                            break
                    if company != ticker:
                        break
            chapter = "未识别章节"
            for page_i, page in enumerate(doc):
                text = page.get_text("text", sort=True).strip()
                # Repeated running headers and page counters are noise for retrieval.
                text = "\n".join(
                    line for line in text.splitlines()
                    if not (company in line and "半年度报告" in line)
                    and not re.fullmatch(r"\s*\d+\s*/\s*\d+\s*", line)
                ).strip()
                tables = []
                try:
                    finder = page.find_tables()
                    tables = [table_markdown(t) for t in finder.tables]
                except Exception:
                    pass
                if not text:
                    text = "[本页未提取到可选中文本，可能是扫描页，需要 OCR]"
                page_parts = [(part, None) for part in split_text(text, args.chunk_chars)]
                page_parts.extend(("【表格自动识别】\n" + table, "页面表格（自动识别）")
                                  for table in tables if table)
                for part_i, (part, forced_section) in enumerate(page_parts, start=1):
                    headings = list(heading_candidates(part))
                    if forced_section:
                        section = forced_section
                    elif headings:
                        section = headings[-1]
                        chapter = section
                    else:
                        section = chapter
                    record = {
                        "id": f"{ticker}-p{page_i+1}-c{part_i}",
                        "company": company,
                        "ticker": ticker,
                        "report_file": pdf.name,
                        "section": section,
                        "pdf_page": page_i + 1,
                        "text": part,
                    }
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1
            print(f"{pdf.name}: {len(doc)} pages")
    print(f"Wrote {count} chunks to {args.output}")


if __name__ == "__main__":
    main()
