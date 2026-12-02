"""Train, tune, threshold, explain and persist churn models."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from .features import NUMERIC_FEATURES, CATEGORICAL_FEATURES


def make_preprocessor() -> ColumnTransformer:
    """Create the shared median/mode imputation and encoding pipeline."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])


def cost(y_true, y_pred):
    """Calculate false-negative/false-positive retention cost."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return 1200 * fn + 300 * fp, (tn, fp, fn, tp)


def run_churn(table: pd.DataFrame, output_dir: Path) -> dict:
    """Run the complete leak-free Part B workflow."""
    output_dir.mkdir(parents=True, exist_ok=True)
    y = table["churned"].astype(int)
    X = table.drop(columns=["churned", "subscriber_id"])
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42)

    base_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    preprocessor = make_preprocessor()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    majority = Pipeline([("preprocess", preprocessor), ("model", DummyClassifier(strategy="most_frequent"))])
    majority.fit(X_train[base_features], y_train)
    majority_pred = majority.predict(X_val[base_features])

    logistic = Pipeline([("preprocess", make_preprocessor()), ("model", LogisticRegression(max_iter=1000))])
    log_grid = GridSearchCV(logistic, {"model__C":[0.01,0.1,1,10,100]}, cv=cv, scoring="f1")
    log_grid.fit(X_train[base_features], y_train)

    forest = Pipeline([("preprocess", make_preprocessor()), ("model", RandomForestClassifier(random_state=42))])
    forest_grid = GridSearchCV(
        forest,
        {"model__n_estimators":[50,100,150], "model__max_depth":[3,4,5,6,8], "model__max_features":[3,4,5]},
        cv=cv, scoring="f1", n_jobs=-1)
    forest_grid.fit(X_train[base_features], y_train)

    def threshold_metrics(model):
        probabilities = model.predict_proba(X_val[base_features])[:,1]
        thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)
        curve = []
        for threshold in thresholds:
            pred = (probabilities >= threshold).astype(int)
            total, counts = cost(y_val, pred)
            curve.append((float(threshold), int(total)))
        threshold, val_cost = min(curve, key=lambda x:(x[1],x[0]))
        test_prob = model.predict_proba(X_test[base_features])[:,1]
        test_pred = (test_prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, test_pred, labels=[0,1]).ravel()
        return {
            "threshold": threshold, "validation_cost": val_cost,
            "TN":int(tn), "FP":int(fp), "FN":int(fn), "TP":int(tp),
            "precision":float(precision_score(y_test,test_pred)),
            "recall":float(recall_score(y_test,test_pred)),
            "f1":float(f1_score(y_test,test_pred)),
            "cost":cost(y_test,test_pred)[0],
        }, test_prob

    log_test, log_prob = threshold_metrics(log_grid.best_estimator_)
    forest_test, forest_prob = threshold_metrics(forest_grid.best_estimator_)
    selected_name = "logistic" if log_test["validation_cost"] <= forest_test["validation_cost"] else "random_forest"
    selected = log_grid.best_estimator_ if selected_name == "logistic" else forest_grid.best_estimator_
    selected_threshold = log_test["threshold"] if selected_name == "logistic" else forest_test["threshold"]
    joblib.dump(selected, output_dir/"churn_model.joblib")

    test_prob = selected.predict_proba(X_test[base_features])[:,1]
    test_ids = table.loc[X_test.index, "subscriber_id"]
    scores = pd.DataFrame({
        "subscriber_id": test_ids.values,
        "churn_probability": test_prob,
        "churned": y_test.values,
    })
    scores.to_csv(output_dir/"test_scores.csv", index=False)

    # Reload verification.
    reloaded = joblib.load(output_dir/"churn_model.joblib")
    reload_pred = reloaded.predict(X_test[base_features])
    original_pred = selected.predict(X_test[base_features])
    exact_reload = bool(np.array_equal(original_pred, reload_pred))

    simple_log = Pipeline([("preprocess", make_preprocessor()), ("model", LogisticRegression(max_iter=1000))]).fit(X_train[base_features], y_train)
    simple_tree = Pipeline([("preprocess", make_preprocessor()), ("model", DecisionTreeClassifier(random_state=42))]).fit(X_train[base_features], y_train)
    simple_forest = Pipeline([("preprocess", make_preprocessor()), ("model", RandomForestClassifier(n_estimators=100, random_state=42))]).fit(X_train[base_features], y_train)
    def model_metrics(pipeline):
        pred=pipeline.predict(X_val[base_features])
        return {"accuracy":float(accuracy_score(y_val,pred)),"precision":float(precision_score(y_val,pred))}
    log_pred=simple_log.predict(X_val[base_features])
    tree_pred=simple_tree.predict(X_val[base_features])
    forest_pred=simple_forest.predict(X_val[base_features])

    leakage_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["closure_request_logged","next_cycle_recharge_inr"]
    leakage_num = [c for c in leakage_features if c in NUMERIC_FEATURES or c=="next_cycle_recharge_inr"]
    leakage_cat = [c for c in leakage_features if c in CATEGORICAL_FEATURES or c=="closure_request_logged"]
    def leakage_preprocess():
        return ColumnTransformer([
            ("numeric",Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())]),leakage_num),
            ("categorical",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("encoder",OneHotEncoder(handle_unknown="ignore"))]),leakage_cat),
        ])
    leak_pipe=Pipeline([("preprocess",leakage_preprocess()),("model",RandomForestClassifier(n_estimators=100,random_state=42))])
    leak_pipe.fit(X_train[leakage_features],y_train)
    leak_pred=leak_pipe.predict(X_val[leakage_features])
    noleak_pipe=Pipeline([("preprocess",make_preprocessor()),("model",RandomForestClassifier(n_estimators=100,random_state=42))])
    noleak_pipe.fit(X_train[base_features],y_train)
    noleak_pred=noleak_pipe.predict(X_val[base_features])

    # Depth sweep.
    depth_rows=[]
    for depth in range(1,11):
        pipe=Pipeline([("preprocess",make_preprocessor()),("model",DecisionTreeClassifier(random_state=42,max_depth=depth))])
        pipe.fit(X_train[base_features],y_train)
        depth_rows.append({"depth":depth,"train_accuracy":float(accuracy_score(y_train,pipe.predict(X_train[base_features]))),"validation_f1":float(f1_score(y_val,pipe.predict(X_val[base_features])))})

    # Preprocessing statistics.
    fit_preprocessor=make_preprocessor().fit(X_train[base_features])
    transformed=fit_preprocessor.transform(X_train[base_features])
    names=fit_preprocessor.get_feature_names_out()
    median_age=float(fit_preprocessor.named_transformers_["numeric"].named_steps["imputer"].statistics_[1])
    tenure_mean=float(fit_preprocessor.named_transformers_["numeric"].named_steps["scaler"].mean_[0])

    # Feature importance and coefficients.
    rf_model=forest_grid.best_estimator_
    rf_names=rf_model.named_steps["preprocess"].get_feature_names_out()
    rf_importances=sorted(zip(rf_names,rf_model.named_steps["model"].feature_importances_),key=lambda x:x[1],reverse=True)[:5]
    lr_model=log_grid.best_estimator_
    lr_names=lr_model.named_steps["preprocess"].get_feature_names_out()
    lr_coef=sorted(zip(lr_names,lr_model.named_steps["model"].coef_[0]),key=lambda x:abs(x[1]),reverse=True)[:10]

    report={
        "split_sizes":{"train":len(X_train),"validation":len(X_val),"test":len(X_test),"train_churners":int(y_train.sum()),"validation_churners":int(y_val.sum()),"test_churners":int(y_test.sum())},
        "class_balance":{"churners":int(y.sum()),"percentage":float(y.mean()*100)},
        "preprocessing":{"output_columns":len(names),"median_age":median_age,"tenure_train_mean":tenure_mean,"tenure_full_mean":float(table["tenure_months"].mean()),"no_missing":bool(not np.isnan(transformed.toarray()).any()) if hasattr(transformed,"toarray") else bool(not np.isnan(transformed).any())},
        "majority":{"accuracy":float(accuracy_score(y_val,majority_pred)),"f1":float(f1_score(y_val,majority_pred))},
        "logistic_default":{"accuracy":float(accuracy_score(y_val,log_pred)),"precision":float(precision_score(y_val,log_pred))},
        "simple_models":{
            "logistic":{"accuracy":float(accuracy_score(y_val,log_pred)),"precision":float(precision_score(y_val,log_pred)),"recall":float(recall_score(y_val,log_pred)),"f1":float(f1_score(y_val,log_pred))},
            "decision_tree":{"train_accuracy":float(accuracy_score(y_train,simple_tree.predict(X_train[base_features]))),"validation_f1":float(f1_score(y_val,tree_pred))},
            "random_forest":{"train_accuracy":float(accuracy_score(y_train,simple_forest.predict(X_train[base_features]))),"validation_f1":float(f1_score(y_val,forest_pred))},
        },
        "depth_sweep":depth_rows,
        "leakage":{"with":{"accuracy":float(accuracy_score(y_val,leak_pred)),"f1":float(f1_score(y_val,leak_pred))},"without":{"accuracy":float(accuracy_score(y_val,noleak_pred)),"f1":float(f1_score(y_val,noleak_pred))}},
        "grid":{"logistic":{"combinations":5,"fits":25,"best_params":log_grid.best_params_,"mean_f1":float(log_grid.best_score_), "std_f1":float(log_grid.cv_results_["std_test_score"][log_grid.best_index_])},"random_forest":{"combinations":45,"fits":225,"best_params":forest_grid.best_params_,"mean_f1":float(forest_grid.best_score_), "std_f1":float(forest_grid.cv_results_["std_test_score"][forest_grid.best_index_])}},
        "threshold":{"logistic":log_test,"random_forest":forest_test},
        "selected_model":selected_name,"selected_threshold":selected_threshold,"reload_exact":exact_reload,
        "feature_importances":[{"feature":str(n),"importance":float(v)} for n,v in rf_importances],
        "logistic_coefficients":[{"feature":str(n),"coefficient":float(v)} for n,v in lr_coef],
    }
    (output_dir/"churn_report.json").write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    return report
