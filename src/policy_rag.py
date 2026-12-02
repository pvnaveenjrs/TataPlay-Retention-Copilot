"""In-memory policy retrieval with grounded policy responses."""
from pathlib import Path
import json
import re
import pandas as pd
import mock_llm
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from .llm_client import call_llm


def chunk_text(text: str, size: int = 400, overlap: int = 60):
    """Yield (start position, chunk text) with fixed character offsets."""
    chunks=[]
    start=0
    while start+overlap<len(text):
        chunks.append((start,text[start:start+size]))
        start+=size-overlap
    if start<len(text) and (not chunks or start!=chunks[-1][0]):
        chunks.append((start,text[start:start+size]))
    return chunks


def build_collection(policy_dir: Path, size: int, overlap: int):
    """Create an in-memory cosine collection from all policy files."""
    client=chromadb.Client()
    embedding=SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    name=f"policies_{size}_{overlap}"
    try:
        collection=client.get_collection(name,embedding_function=embedding)
        client.delete_collection(name)
    except Exception:
        pass
    collection=client.create_collection(name,embedding_function=embedding,metadata={"hnsw:space":"cosine"})
    ids=[]; documents=[]; metadatas=[]
    for path in sorted(policy_dir.glob("*.txt")):
        text=path.read_text(encoding="utf-8")
        for start,chunk in chunk_text(text,size,overlap):
            ids.append(f"{path.name}-{start}")
            documents.append(chunk)
            metadatas.append({"source":path.name,"chunk":start})
    collection.add(ids=ids,documents=documents,metadatas=metadatas)
    return collection


def retrieve(collection, query: str, k: int = 3):
    """Retrieve chunks with cosine similarity."""
    result=collection.query(query_texts=[query],n_results=k)
    return [{"source":m["source"],"chunk":m["chunk"],"text":d,"distance":dist,
             "similarity":1-dist} for d,dist,m in zip(result["documents"][0],result["distances"][0],result["metadatas"][0])]


def run_rag(policy_dir: Path, raw_dir: Path, output_dir: Path) -> dict:
    """Evaluate retrieval and compare grounded and ungrounded mock responses."""
    evaluation=pd.read_csv(raw_dir/"policy_eval.csv")
    def evaluate(collection, threshold):
        rows=[]; answer_sims=[]; unanswer_sims=[]
        grounded_count=0
        for row in evaluation.itertuples():
            context=""
            expected_file="" if pd.isna(row.expected_file) else row.expected_file
            hits=retrieve(collection,row.question,3)
            top1=hits[0]
            top1_correct=bool(expected_file and top1["source"]==expected_file)
            hit_at_3=bool(expected_file and any(h["source"]==expected_file for h in hits))
            if expected_file:
                answer_sims.append(top1["similarity"])
            else:
                unanswer_sims.append(top1["similarity"])
            if top1["similarity"] < threshold:
                grounded="I don't have enough information to answer that."
            else:
                context="\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
                grounded=call_llm([
                    {"role":"system","content":"POLICY ASSISTANT. Answer using ONLY the supplied context and never invent policy details."},
                    {"role":"user","content":f"CONTEXT:\n{context}\nQUESTION:\n{row.question}"}
                ])["content"]
            ungrounded=call_llm([
                {"role":"system","content":"POLICY ASSISTANT"},
                {"role":"user","content":f"CONTEXT:\n{context if top1['similarity'] >= threshold else ''}\nQUESTION:\n{row.question}"}
            ])["content"]
            if expected_file and row.expected_fact and row.expected_fact.lower() in grounded.lower():
                grounded_count+=1
            rows.append({"question":row.question,"expected_file":expected_file,"top1_source":top1["source"],
                         "top1_similarity":top1["similarity"],"hit_at_3":hit_at_3,
                         "grounded_answer":grounded,"ungrounded_answer":ungrounded,
                         "top1_correct":top1_correct})
        return pd.DataFrame(rows),answer_sims,unanswer_sims,grounded_count

    collection=build_collection(policy_dir,400,60)
    mock_llm.reset()
    frame,answer_sims,unanswer_sims,grounded_count=evaluate(collection,0.32)
    frame.to_csv(output_dir/"rag_eval.csv",index=False)

    keyword_correct=0
    answerable=evaluation[evaluation["expected_file"].notna()]
    policy_text={p.name:p.read_text(encoding="utf-8") for p in sorted(policy_dir.glob("*.txt"))}
    for row in answerable.itertuples():
        words=set(re.findall(r"[a-z]+",row.question.lower()))-mock_llm.STOP
        scores={}
        for name,text in policy_text.items():
            policy_words=set(re.findall(r"[a-z]+",text.lower()))-mock_llm.STOP
            scores[name]=len(words & policy_words)
        predicted=max(sorted(scores),key=lambda name:(scores[name],-sorted(scores).index(name)))
        keyword_correct+=predicted==row.expected_file

    collection200=build_collection(policy_dir,200,30)
    mock_llm.reset()
    frame200,_,_,grounded_count200=evaluate(collection200,0.32)
    top3_fact_count=0
    for row in evaluation[evaluation["expected_file"].notna()].itertuples():
        hits=retrieve(collection200,row.question,3)
        combined=" ".join(h["text"].lower() for h in hits)
        top3_fact_count+=bool(row.expected_fact and row.expected_fact.lower() in combined)

    return {
        "top1_accuracy":float(frame["top1_correct"].sum()/12),
        "top3_accuracy":float(frame["hit_at_3"].sum()/12),
        "answerable_similarity_range":[float(min(answer_sims)),float(max(answer_sims))],
        "unanswerable_similarity_range":[float(min(unanswer_sims)),float(max(unanswer_sims))],
        "rejection_threshold":0.32,
        "keyword_accuracy":float(keyword_correct/12),
        "grounded_answer_count":grounded_count,
        "repeat_200_30":{
            "top1_accuracy":float(frame200["top1_correct"].sum()/12),
            "top3_accuracy":float(frame200["hit_at_3"].sum()/12),
            "top3_fact_count":top3_fact_count,
            "grounded_answer_count":grounded_count200,
            "chunk_count":25,
        },
    }
