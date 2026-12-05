# LLM Eval Harness

A lightweight harness for **evaluating LLM outputs**: compare model answers against reference answers and rubric points, and optionally ask an LLM judge for a 1-5 grade.

## Metrics
| Metric | What it measures |
|---|---|
| Token F1 | Word overlap with the reference answer (SQuAD-style) |
| Rubric coverage | Share of rubric points the answer covers |
| LLM judge (optional) | 1-5 correctness/completeness grade with a reason |

## Data format
One JSON object per line (see data/sample.jsonl):
```json
{"id": 1, "question": "...", "reference": "...", "rubric": ["point"], "answer": "..."}
```

## Run
```bash
python evaluate.py data/sample.jsonl
# with an LLM judge
pip install openai && export OPENAI_API_KEY=...
python evaluate.py data/sample.jsonl --judge
```

Per-item results are written to results.jsonl and a summary is printed.

## Why
Writing good rubrics and gold answers is half of building reliable AI systems. This repo is a small playground for that workflow.

## Roadmap
- [ ] Semantic similarity (embedding) metric
- [ ] Pairwise model comparison
- [ ] HTML report
