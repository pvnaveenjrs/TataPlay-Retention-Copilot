"""K-Means subscriber segmentation."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

CLUSTER_FEATURES=["tenure_months","hours_watched_per_week","monthly_recharge_inr"]


def run_segmentation(subscribers: pd.DataFrame, output_dir: Path) -> dict:
    """Fit K=2..8, select K=4, profile and save subscriber segments."""
    output_dir.mkdir(parents=True,exist_ok=True)
    scaler=StandardScaler()
    X=scaler.fit_transform(subscribers[CLUSTER_FEATURES])
    k_rows=[]
    models={}
    for k in range(2,9):
        model=KMeans(n_clusters=k,n_init=10,random_state=42)
        labels=model.fit_predict(X)
        k_rows.append({"k":k,"inertia":float(model.inertia_), "silhouette":float(silhouette_score(X,labels))})
        models[k]=model
    k=4
    model=models[k]
    labels=model.labels_
    out=subscribers[["subscriber_id"]].copy()
    out["segment_id"]=labels
    profiles=[]
    temp=subscribers.copy()
    temp["segment_id"]=labels
    premium_id=int(temp.groupby("segment_id")["monthly_recharge_inr"].mean().idxmax())
    risk_id=int(temp.groupby("segment_id")["churned"].mean().idxmax())
    names={}
    for sid in sorted(temp["segment_id"].unique()):
        if sid==premium_id:
            name="Premium"
        elif sid==risk_id:
            name="At-Risk"
        elif temp.loc[temp["segment_id"]==sid,"hours_watched_per_week"].mean()<12:
            name="Budget Viewers"
        else:
            name="Core Subscribers"
        names[sid]=name
    out["segment_name"]=out["segment_id"].map(names)
    out.to_csv(output_dir/"segments.csv",index=False)
    for sid in sorted(temp["segment_id"].unique()):
        g=temp[temp["segment_id"]==sid]
        profiles.append({"segment_id":int(sid),"segment_name":names[sid],"size":len(g),
                         "mean_tenure":float(g["tenure_months"].mean()),
                         "mean_hours":float(g["hours_watched_per_week"].mean()),
                         "mean_monthly_recharge":float(g["monthly_recharge_inr"].mean()),
                         "churn_rate":float(g["churned"].mean())})
    corr=subscribers[["hours_watched_per_week","hd_hours_per_week","sports_hours_per_week","monthly_recharge_inr"]].corr()
    pairs=[]
    for i,a in enumerate(corr.columns):
        for b in corr.columns[i+1:]:
                         value=float(corr.loc[a,b])
                         if abs(value)>0.9:
                             pairs.append({"feature_1":a,"feature_2":b,"correlation":value})
    (output_dir/"correlation_report.json").write_text(json.dumps({"matrix":corr.to_dict(),"pairs_above_0.9":pairs},indent=2),encoding="utf-8")
    new=np.array([[4,15,520]])
    scaled=scaler.transform(new)
    distances=np.linalg.norm(scaled-model.cluster_centers_,axis=1)
    nearest=int(np.argmin(distances))
    predicted=int(model.predict(scaled)[0])
    return {"k_table":k_rows,"profiles":profiles,"premium_id":premium_id,"risk_id":risk_id,
            "new_subscriber":{"scaled":scaled.tolist(),"distances":distances.tolist(),"nearest":nearest,
                              "nearest_name":names[nearest],"predict":predicted},
            "correlation_pairs":pairs}
