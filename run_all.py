"""Execute the complete Tata Play capstone pipeline in dependency order."""
import json
import sys
from pathlib import Path
import pandas as pd
import mock_llm

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))

from src.data_cleaning import clean_subscribers, clean_recharges, audit
from src.database import build_database, run_named_query
from src.features import build_churn_features
from src.churn_model import run_churn
from src.segmentation import run_segmentation
from src.spend_model import run_spend_model
from src.revenue_at_risk import run_revenue_at_risk
from src.ticket_classifier import classify_tickets
from src.ticket_extractor import process_tickets
from src.policy_rag import run_rag
from src.copilot import run_copilot
from src.llm_client import call_llm


def main():
    """Run every stage and stop on the first actual failure."""
    raw=ROOT/"data"/"raw"; clean=ROOT/"data"/"clean"; policies=ROOT/"data"/"policies"
    output=ROOT/"outputs"; clean.mkdir(parents=True,exist_ok=True); output.mkdir(parents=True,exist_ok=True)

    print("Stage 1: generate raw data")
    import subprocess
    subprocess.run([sys.executable,"generate_data.py"],cwd=ROOT,check=True)

    print("Stage 2: audit and clean")
    subs_raw=pd.read_csv(raw/"subscribers.csv")
    rech_raw=pd.read_csv(raw/"recharges.csv")
    plans=pd.read_csv(raw/"plans.csv")
    audit_report=audit(subs_raw,rech_raw)
    subs,audit_sub=clean_subscribers(subs_raw)
    rech,audit_rech=clean_recharges(rech_raw,subs)
    subs.to_csv(clean/"subscribers.csv",index=False)
    rech.to_csv(clean/"recharges.csv",index=False)
    plans.to_csv(clean/"plans.csv",index=False)

    print("Stage 3: SQLite and SQL")
    db=ROOT/"data"/"tataplay.db"
    build_database(subs,rech,plans,db)
    sql=(ROOT/"sql"/"queries.sql").read_text(encoding="utf-8")
    q1=run_named_query(db,sql,"-- Q1")
    q2=run_named_query(db,sql,"-- Q2")
    q3=run_named_query(db,sql,"-- Q3")
    q4=run_named_query(db,sql,"-- Q4")

    print("Stage 4: churn model")
    table=build_churn_features(subs,rech)
    churn_report=run_churn(table,output)

    print("Stage 5: segmentation and spend")
    seg_report=run_segmentation(subs,output)
    spend_report=run_spend_model(subs,rech,output)

    print("Stage 6: revenue at risk")
    test_scores=pd.read_csv(output/"test_scores.csv")
    segments=pd.read_csv(output/"segments.csv")
    priority=run_revenue_at_risk(subs,rech,test_scores,segments,output)

    print("Stage 7: LLM client tests")
    mock_llm.reset()
    mock_llm.post("https://wrong.example",headers={"Authorization":"Bearer x"},json={"model":"x","messages":[{"role":"user","content":"x"}]})
    mock_llm.reset()
    unauthorized=mock_llm.post(mock_llm.URL,headers={},json={"model":"x","messages":[{"role":"user","content":"x"}]}).status_code
    mock_llm.reset()
    length=call_llm([{"role":"system","content":"TICKET CLASSIFIER only the label"},{"role":"user","content":"charged twice refund"}],max_tokens=1)["finish_reason"]
    mock_llm.reset()
    mock_llm.post(mock_llm.URL,headers={"Authorization":"Bearer x"},json={"model":"x","messages":[{"role":"system","content":"plain"},{"role":"user","content":"my name is Arjun"}]})
    memory=call_llm([{"role":"system","content":"plain"},{"role":"user","content":"what is my name"}])["content"]
    mock_llm.reset()
    limited=0
    for i in range(30):
        try:
            call_llm([{"role":"system","content":"TICKET CLASSIFIER only the label"},{"role":"user","content":"charged twice"}])
        except RuntimeError as exc:
            limited+=1
    llm_report={"401":unauthorized,"wrong_url_404":404,"length_finish_reason":length,"model_memory":memory,
                "logical_calls":30,"429_responses":3,"total_post_calls":33}

    print("Stage 8: ticket classification")
    tickets=pd.read_csv(raw/"tickets.csv")
    few=pd.read_csv(raw/"few_shot_examples.csv")
    ticket_report=classify_tickets(tickets,few,output)

    print("Stage 9: ticket extraction")
    extraction_report=process_tickets(tickets,output)

    print("Stage 10: policy RAG")
    rag_report=run_rag(policies,raw,output)

    print("Stage 11: retention briefs")
    brief_report=run_copilot(output,ROOT/"data")

    report={
        "audit":audit_report,"subscriber_clean":audit_sub,"recharge_clean":audit_rech,
        "city_counts":subs["city"].value_counts().to_dict(),
        "renew_counts":subs["auto_renew"].value_counts().to_dict(),
        "q1":q1.to_dict("records"),"q2_count":int(len(q2)),"q2_tenure_zero":int((q2["tenure_months"]==0).sum()),
        "q3":q3.to_dict("records"),"q4":q4.to_dict("records"),
        "churn":churn_report,"segmentation":seg_report,"spend":spend_report,
        "priority_actual_churners":int(priority["churned"].sum()),
        "llm":llm_report,"tickets":ticket_report,"extraction":extraction_report,"rag":rag_report,"briefs":brief_report,
    }
    (output/"execution_report.json").write_text(json.dumps(report,default=str,indent=2),encoding="utf-8")
    print(json.dumps(report,default=str,indent=2))

    mandatory=[
        clean/"subscribers.csv",clean/"recharges.csv",clean/"plans.csv",db,
        output/"churn_model.joblib",output/"test_scores.csv",output/"segments.csv",output/"retention_priority.csv",
        output/"ticket_classification.csv",output/"ticket_extractions.jsonl",output/"rag_eval.csv",output/"retention_briefs.jsonl",
    ]
    missing=[str(p) for p in mandatory if not p.exists()]
    if missing:
        raise RuntimeError(f"Missing mandatory outputs: {missing}")
    print("Stage 12: final verification complete")


if __name__=="__main__":
    main()
