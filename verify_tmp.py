# Fast verification: exercises the REAL pipeline builders + persistence path,
# just with a small XGBoost so it finishes quickly. Validates train logic,
# then evaluate + predict will run against the saved artifact.
import json, time
from datetime import datetime, timezone
import joblib
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
from src import config
from src.data import get_train_test
from src.train import _make_pipeline

t=time.time()
X_tr,X_te,y_tr,y_te = get_train_test()
pipe = _make_pipeline(XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.1,
                                    eval_metric="logloss", random_state=42))
pipe.fit(X_tr,y_tr)
proba = pipe.predict_proba(X_te)[:,1]
auc = roc_auc_score(y_te, proba)
config.MODEL_DIR.mkdir(exist_ok=True)
joblib.dump(pipe, config.MODEL_PATH)
json.dump({"trained_at_utc":datetime.now(timezone.utc).isoformat(),
           "test_roc_auc":round(float(auc),4),"n_train_rows":len(X_tr),
           "n_test_rows":len(X_te),"features":config.ALL_FEATURES,
           "model_type":"XGBClassifier (SMOTE + preprocessing pipeline)"},
          open(config.METADATA_PATH,"w"), indent=2)
print(f"AUC={auc:.4f}  saved_model={config.MODEL_PATH.exists()}  secs={time.time()-t:.1f}")
