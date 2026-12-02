"""Predict next-cycle recharge spend and run stability experiments."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
SPEND_FEATURES=["monthly_recharge_inr","tenure_months","hours_watched_per_week","hd_hours_per_week","sports_hours_per_week","channels_watched","support_calls_90d"]
ALPHA_GRID=[0.001,0.01,0.1,0.5,1,2,3,10,30,100]


def run_spend_model(subscribers: pd.DataFrame, recharges: pd.DataFrame, output_dir: Path) -> dict:
    """Build spend models for non-churners and persist the fitted best Ridge."""
    from .features import build_churn_features
    table=build_churn_features(subscribers,recharges)
    table=table[table["churned"]==0].copy()
    X=table[SPEND_FEATURES]
    y=pd.to_numeric(table["next_cycle_recharge_inr"],errors="coerce")
    valid=y.notna()
    X=X.loc[valid]; y=y.loc[valid]
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.20,random_state=42)
    models={}
    linear=Pipeline([("scale",StandardScaler()),("model",LinearRegression())]).fit(X_train,y_train)
    ridge=Pipeline([("scale",StandardScaler()),("model",Ridge())])
    lasso=Pipeline([("scale",StandardScaler()),("model",Lasso(max_iter=10000))])
    ridge_grid=GridSearchCV(ridge,{"model__alpha":ALPHA_GRID},cv=5,scoring="r2",n_jobs=-1).fit(X_train,y_train)
    lasso_grid=GridSearchCV(lasso,{"model__alpha":ALPHA_GRID},cv=5,scoring="r2",n_jobs=-1).fit(X_train,y_train)
    def metrics(model):
        pred=model.predict(X_test)
        return {
            "test_r2":float(r2_score(y_test,pred)),
            "mae":float(mean_absolute_error(y_test,pred)),
            "rmse":float(np.sqrt(mean_squared_error(y_test,pred)))}
    lasso_best=lasso_grid.best_estimator_
    lasso_coef=lasso_best.named_steps["model"].coef_
    import joblib
    joblib.dump(ridge_grid.best_estimator_,output_dir/"ridge_spend_model.joblib")
    stability={}
    coef_linear=[]; coef_ridge=[]
    for seed in range(5):
        sample=X_train.sample(frac=0.8,random_state=seed)
        yy=y_train.loc[sample.index]
        lp=Pipeline([("scale",StandardScaler()),("model",LinearRegression())]).fit(sample,yy)
        rp=Pipeline([("scale",StandardScaler()),("model",Ridge(alpha=30))]).fit(sample,yy)
        index=SPEND_FEATURES.index("hours_watched_per_week")
        coef_linear.append(float(lp.named_steps["model"].coef_[index]))
        coef_ridge.append(float(rp.named_steps["model"].coef_[index]))
    stability={"linear_population_std":float(np.std(coef_linear,ddof=0)),
               "ridge_population_std":float(np.std(coef_ridge,ddof=0)),
               "linear_coefficients":coef_linear,"ridge_coefficients":coef_ridge}
    report={
        "linear":metrics(linear),
        "ridge":{"best_alpha":float(ridge_grid.best_params_["model__alpha"]),
                 "cv_r2":float(ridge_grid.best_score_),**metrics(ridge_grid.best_estimator_)},
        "lasso":{"best_alpha":float(lasso_grid.best_params_["model__alpha"]),
                 "cv_r2":float(lasso_grid.best_score_),**metrics(lasso_grid.best_estimator_)},
        "lasso_zero_coefficients":[{"feature":f,"coefficient":float(c)} for f,c in zip(SPEND_FEATURES,lasso_coef) if abs(c)<1e-10],
        "stability":stability,
    }
    (output_dir/"spend_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report
