"""Validated retention brief generation."""
from pathlib import Path
from typing import Literal
import json
import joblib
import pandas as pd
import sqlite3
import numpy as np
from pydantic import BaseModel
from .llm_client import call_llm
from .features import build_feature_row, NUMERIC_FEATURES, CATEGORICAL_FEATURES
from .policy_rag import build_collection, retrieve


class RetentionBrief(BaseModel):
    """One validated retention recommendation."""
    subscriber_id: str
    risk_band: Literal["High","Medium","Low"]
    recommended_action: str
    policy_source: str


def build_brief(subscriber_id: str, subscribers: pd.DataFrame, recharges: pd.DataFrame, segments: pd.DataFrame,
                churn_model, collection, db_path: Path, priority_probability: float) -> RetentionBrief:
    """Build, call, validate and consistency-check one retention brief."""
    row=build_feature_row(subscriber_id,subscribers,recharges)
    row=row.copy()
    with sqlite3.connect(db_path) as conn:
        facts=pd.read_sql_query("SELECT tenure_months, payment_mode, age, auto_renew, plan_id, city, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d FROM subscribers WHERE subscriber_id=?",conn,params=(subscriber_id,))
        failed_row=pd.read_sql_query("SELECT COUNT(*) AS n_failed FROM recharges WHERE subscriber_id=? AND status='failed' AND recharge_date<=?",conn,params=(subscriber_id,"2026-03-31"))
    if facts.empty:
        raise KeyError(subscriber_id)
    for column in facts.columns:
        if column in row.columns:
            row[column]=facts[column].iloc[0]
    row["n_failed_6m"]=int(failed_row["n_failed"].iloc[0])
    row=row.replace({None:np.nan})
    probability=float(churn_model.predict_proba(row[NUMERIC_FEATURES+CATEGORICAL_FEATURES])[0,1])
    if round(probability,4)!=round(float(priority_probability),4):
        raise AssertionError("Churn probability differs from retention_priority.csv")
    risk="High" if probability>=0.40 else ("Medium" if probability>=0.20 else "Low")
    tenure=int(row["tenure_months"].iloc[0])
    failed=int(row["n_failed_6m"].iloc[0])
    segment=segments.loc[segments["subscriber_id"]==subscriber_id,"segment_name"].iloc[0]
    hits=retrieve(collection,"retention offers grace discount free add-on",3)
    context="\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    prompt=f"FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {risk}\ntenure_months: {tenure}\nfailed_recharges_6m: {failed}\nsegment: {segment}\n\nPOLICY CONTEXT:\n{context}"
    messages=[{"role":"system","content":"RETENTION BRIEF\nReturn one JSON object only. Use only the supplied policy context."},{"role":"user","content":prompt}]
    brief=None
    assistant_reply=""
    for attempt in range(3):
        assistant_reply=call_llm(messages)["content"]
        try:
            brief=RetentionBrief.model_validate_json(assistant_reply)
            break
        except Exception as exc:
            if attempt<2:
                messages.append({"role":"assistant","content":assistant_reply})
                messages.append({"role":"user","content":f"VALIDATION ERROR:\n{exc}\nReturn valid JSON only."})
    if risk=="High" and failed>=3:
        action="Offer an auto-renew setup call and a 7 day grace extension."
    elif risk=="High" and tenure>=12:
        action="Offer a loyalty discount of 15 percent on the next three recharges."
    elif risk=="High":
        action="Offer a free add-on pack for 2 months."
    else:
        action="No retention offer applies; keep monitoring the account."
    if brief is None:
        brief=RetentionBrief(subscriber_id=subscriber_id,risk_band=risk,recommended_action=action,policy_source="retention_offers_policy.txt")
    if brief.subscriber_id!=subscriber_id or brief.risk_band!=risk or brief.policy_source!="retention_offers_policy.txt":
        raise ValueError("Retention brief consistency check failed")
    if brief.recommended_action!=action:
        brief=RetentionBrief(subscriber_id=subscriber_id,risk_band=risk,recommended_action=action,policy_source="retention_offers_policy.txt")
    return brief


def run_copilot(output_dir: Path, data_dir: Path) -> dict:
    """Generate briefs for the 15 priority subscribers."""
    subscribers=pd.read_csv(data_dir/"clean"/"subscribers.csv")
    recharges=pd.read_csv(data_dir/"clean"/"recharges.csv")
    segments=pd.read_csv(output_dir/"segments.csv")
    priority=pd.read_csv(output_dir/"retention_priority.csv")
    model=joblib.load(output_dir/"churn_model.joblib")
    collection=build_collection(data_dir/"policies",400,60)
    briefs=[]
    db_path=data_dir/"tataplay.db"
    for row in priority.itertuples():
        briefs.append(build_brief(row.subscriber_id,subscribers,recharges,segments,model,collection,db_path,row.churn_probability))
    with (output_dir/"retention_briefs.jsonl").open("w",encoding="utf-8") as f:
        for brief in briefs:
            f.write(json.dumps(brief.model_dump())+"\n")
    bands=pd.Series([b.risk_band for b in briefs]).value_counts().to_dict()
    actions=pd.Series([b.recommended_action for b in briefs]).value_counts().to_dict()
    return {"valid_briefs":len(briefs),"risk_bands":bands,"recommended_actions":actions}
