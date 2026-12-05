import pandas as pd

def results_to_csv(results) -> bytes:
    rows = [{"model": r["model_name"], **r["metrics"]} for r in results]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
