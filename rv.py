# Real-data verification: trains the actual pipeline (preprocess+SMOTE+XGB) on
# the full Telco data, reports held-out AUC, and saves the model artifact.
import json, time
from datetime import datetime, timezone
import joblib
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, classification_report
from src import config
from src.data import get_train_test
from src.train import _make_pipeline

t=time.time()
Xtr,Xte,ytr,yte = get_train_test()
pipe = _make_pipeline(XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                    subsample=0.9, colsample_bytree=0.9,
                                    eval_metric="logloss", random_state=42))
pipe.fit(Xtr,ytr)
proba = pipe.predict_proba(Xte)[:,1]
auc = roc_auc_score(yte, proba)
config.MODEL_DIR.mkdir(exist_ok=True)
joblib.dump(pipe, config.MODEL_PATH)
json.dump({"trained_at_utc":datetime.now(timezone.utc).isoformat(),
           "test_roc_auc":round(float(auc),4),"n_train_rows":len(Xtr),
           "n_test_rows":len(Xte),"features":config.ALL_FEATURES,
           "dataset":"IBM Telco Customer Churn (7043 rows)",
           "model_type":"XGBClassifier (SMOTE + preprocessing pipeline)"},
          open(config.METADATA_PATH,"w"), indent=2)
print(f"Train {len(Xtr)} | Test {len(Xte)} | churn {ytr.mean():.3f}")
print(f"Held-out ROC-AUC = {auc:.4f}  ({time.time()-t:.1f}s)")
print(classification_report(yte,(proba>=0.5).astype(int),target_names=['Stay','Churn']))
