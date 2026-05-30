"""
generate_data.py  (DEPRECATED)
==============================
This project originally trained on a synthetic dataset produced here. It now
runs on the **real IBM Telco Customer Churn** dataset
(`data/telco_churn.csv`), so this generator is no longer part of the pipeline.

The file is kept only as a historical reference. To get the data, download
`WA_Fn-UseC_-Telco-Customer-Churn.csv` from Kaggle (search "Telco Customer
Churn") and save it as `data/telco_churn.csv`. Everything else (`src/data.py`,
`src/train.py`, ...) reads from there.
"""

if __name__ == "__main__":
    print(
        "This generator is deprecated. The project uses the real Telco dataset "
        "at data/telco_churn.csv. See the module docstring for download steps."
    )
