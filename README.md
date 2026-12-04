# 上市公司半年度报告问答知识库

本项目处理 14 家 A 股公司的 2026 年半年度报告，提供 PDF 文字/表格提取、按页切块、Qwen3-Embedding 与 BM25 混合检索，以及带出处的问答页面。

## 当前能力

- PDF 按页提取；可识别的表格单独保存为 Markdown 行列。
- 每个文本块保留公司、章节、PDF 页码、文件名和稳定块 ID。
- Qwen3-Embedding-0.6B 生成向量；BM25 使用中文字符二元组及英文/数字词项；用 Reciprocal Rank Fusion 合并召回结果。
- Python 标准库本地页面展示证据、检索分数和出处，不需额外安装 Web 框架；默认使用原文证据模式。
- 页面查询会把问题、答案和召回块记录到 `work/query_log.jsonl`，供评测使用。

## 环境

建议 Python 3.11 或更高版本。首次运行会从 Hugging Face 下载 Qwen3-Embedding-0.6B，模型文件约 1.2 GB。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 运行

### 1. 提取 PDF

把报告 PDF 放在同一目录，然后将目录路径传给脚本：

```bash
python src/extract_reports.py "/path/to/annual-reports" work/extracted/chunks.jsonl
```

默认每块最多 1,800 个字符，并在章节/附注标题处优先切块；识别到的表格单独生成 Markdown 块。提取结果需抽查数字、单位、表头和页码，扫描页需要另做 OCR。

### 2. 建索引

```bash
python src/hybrid_index.py build --chunks work/extracted/chunks.jsonl --output work/index --batch-size 8
```

离线且模型已经缓存时可用：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python src/hybrid_index.py build --chunks work/extracted/chunks.jsonl --output work/index --batch-size 8
```

### 3. 命令行检索

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python src/hybrid_index.py query "特变电工 2026 年上半年研发费用是多少？" --top-k 8
```

### 4. 问答页面

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python src/web_app.py
```

浏览器打开 `http://127.0.0.1:8765`。页面默认展示最相关的原文证据及出处；这能避免把 Embedding 模型误当作答案生成模型。跨公司全景题可勾选“逐家公司召回”，避免全局 Top-K 被少数公司占满。页面查询会记入 `work/query_log.jsonl`。

## 数据与来源

报告 PDF 与生成索引默认不纳入 Git。请在 `data/sources.csv` 中登记每份报告的官方公告链接、下载日期和文件名；原始文件放在本机 `data/raw/` 或通过命令行指定的目录。提交前核验 PDF 页码与报告印刷页码的对应关系。

## 评测与交付

- `evaluation/questions.csv`：10 道问题及参考答案；至少 2 道跨公司全景题。
- `evaluation/results.csv`：逐题记录召回块、模型/证据答案、正确性、出处正确性和错误原因。
- `outputs/`：问答页面截图和一页结论。

错误分析需区分 PDF/表格提取、章节切块、检索召回、答案组织和引用映射问题。结论只根据实际 10 题记录填写。

## 本轮提交内容

- 本地问答页面已经启动时可直接访问 `http://127.0.0.1:8765`；页面用特变电工研发费用题可演示答案证据、召回块 ID、向量分、BM25 分和 PDF 页码。
- `evaluation/results.csv` 已记录10题的召回块 ID、出处、对错与错误分析；结果为6题正确、4题未答对。未答对项保留为失败样本，不把人工参考答案冒充系统输出。
- `outputs/conclusion.md` 是一页结论；`data/sources.csv` 登记了用户确认的上交所来源。上交所统一入口已列入，逐份公告直链仍需回查原下载记录。

## 交作业材料

- 一页结论 PDF：`outputs/conclusion.pdf`（可直接作为附件上传）
- 可编辑结论：`outputs/conclusion.md`
- 问答页面截图：在运行页面输入示例题并显示出处后，由提交者截图保存
- 10题逐条记录：`evaluation/results.csv`
