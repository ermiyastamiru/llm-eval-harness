"""Evaluate model answers against references and rubrics.

Input: a JSONL file where each line has
  {"id": ..., "question": ..., "reference": ..., "rubric": ["point 1", ...], "answer": ...}
"""
import argparse
import json
import os
import re
import statistics
from collections import Counter


def normalize(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return [t for t in text.split() if t not in {"a", "an", "the", "of", "and"}]


def token_f1(prediction, reference):
    pred, ref = normalize(prediction), normalize(reference)
    common = Counter(pred) & Counter(ref)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def rubric_coverage(answer, rubric):
    """Fraction of rubric points whose key words mostly appear in the answer."""
    if not rubric:
        return None
    answer_tokens = set(normalize(answer))
    hits = 0
    for point in rubric:
        keys = set(normalize(point))
        if keys and len(keys & answer_tokens) / len(keys) >= 0.6:
            hits += 1
    return hits / len(rubric)


def llm_judge(question, reference, answer):
    """Optional 1-5 grade from an LLM judge (needs OPENAI_API_KEY)."""
    from openai import OpenAI

    client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL"))
    prompt = (
        "Grade the ANSWER against the REFERENCE on a 1-5 scale for correctness and completeness. "
        'Reply with JSON: {"score": int, "reason": str}.\n\n'
        f"QUESTION: {question}\nREFERENCE: {reference}\nANSWER: {answer}"
    )
    resp = client.chat.completions.create(
        model=os.getenv("JUDGE_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    return json.loads(resp.choices[0].message.content)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="JSONL file with question/reference/rubric/answer")
    parser.add_argument("--judge", action="store_true", help="also use an LLM judge")
    parser.add_argument("--out", default="results.jsonl")
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.path, encoding="utf-8") if line.strip()]
    results = []
    for row in rows:
        r = {
            "id": row.get("id"),
            "f1": round(token_f1(row["answer"], row["reference"]), 3),
            "rubric": rubric_coverage(row["answer"], row.get("rubric", [])),
        }
        if args.judge:
            r["judge"] = llm_judge(row["question"], row["reference"], row["answer"])
        results.append(r)
        print(r)

    with open(args.out, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in results)

    print("\n=== Summary ===")
    print(f"items:          {len(results)}")
    print(f"mean token F1:  {statistics.mean(r['f1'] for r in results):.3f}")
    cov = [r["rubric"] for r in results if r["rubric"] is not None]
    if cov:
        print(f"mean rubric:    {statistics.mean(cov):.3f}")
    if args.judge:
        print(f"mean judge:     {statistics.mean(r['judge']['score'] for r in results):.2f} / 5")


if __name__ == "__main__":
    main()
