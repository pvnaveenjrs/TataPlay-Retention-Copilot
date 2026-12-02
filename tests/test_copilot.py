"""Part D output tests."""
import json
import pandas as pd


def test_retention_outputs():
    with open("outputs/retention_briefs.jsonl",encoding="utf-8") as f:
        briefs=[json.loads(line) for line in f if line.strip()]
    assert len(briefs) == 15
    assert all(b["policy_source"]=="retention_offers_policy.txt" for b in briefs)
    rag=pd.read_csv("outputs/rag_eval.csv")
    assert len(rag)==16
    assert list(rag.columns)==["question","expected_file","top1_source","top1_similarity","hit_at_3","grounded_answer","ungrounded_answer","top1_correct"]
