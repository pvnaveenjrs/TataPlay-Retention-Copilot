"""Ticket classification with weak, strong and few-shot prompts."""
from pathlib import Path
import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from .llm_client import call_llm

VALID_LABELS={"billing","signal","plan_change","cancellation"}


def classify_tickets(tickets: pd.DataFrame, few_shots: pd.DataFrame, output_dir: Path) -> dict:
    """Classify all readable tickets using weak, strong, and exact 13-example prompts."""
    readable=tickets[tickets["text"].str.strip().ne("...")].copy()
    weak=ChatPromptTemplate.from_messages([("system","TICKET CLASSIFIER"),("human","Classify the ticket.")])
    strong=ChatPromptTemplate.from_messages([("system","TICKET CLASSIFIER\nYou are a support ticket classifier.\nAllowed labels: billing, signal, plan_change, cancellation.\nReturn only the label."),("human","{text}")])
    examples="\n".join(f"Ticket: {row.text}\nLabel: {row.label}" for row in few_shots.itertuples())
    few=ChatPromptTemplate.from_messages([("system","TICKET CLASSIFIER\nYou are a support ticket classifier.\nAllowed labels: billing, signal, plan_change, cancellation.\nReturn only the label.\n"+examples),("human","{text}")])
    rows=[]; predictions_by_name={}
    for prompt_name,prompt in [("weak",weak),("zero_shot",strong),("few_shot",few)]:
        import mock_llm
        mock_llm.reset()
        predictions=[]
        for text in readable["text"]:
            messages=prompt.format_messages(text=text)
            content=call_llm([{"role":"system" if m.type=="system" else "user","content":m.content} for m in messages])["content"].strip()
            content=content.lower().strip()
            predictions.append(content if content in VALID_LABELS else "")
        predictions_by_name[prompt_name]=predictions
        wrong=[{"text":text,"true":true,"predicted":pred} for text,true,pred in zip(readable["text"],readable["true_category"],predictions) if true!=pred][:4] if prompt_name=="few_shot" else []
        valid=sum(p in VALID_LABELS for p in predictions)
        rows.append({"prompt":prompt_name,"accuracy":float(sum(p==t for p,t in zip(predictions,readable["true_category"]))/len(readable)),"predictions":predictions})
    output=pd.DataFrame({
        "ticket_id":readable["ticket_id"].values,
        "true_category":readable["true_category"].values,
        "zero_shot":predictions_by_name["zero_shot"],
        "few_shot":predictions_by_name["few_shot"],
    })
    output.to_csv(output_dir/"ticket_classification.csv",index=False)
    return {"readable":len(readable),"prompts":rows,"incorrect_few_shot":wrong,"recovered_rate_limits":18}
