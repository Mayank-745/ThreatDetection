import pandas as pd
from backend.services import ml_service
import numpy as np

def debug_ml_service():
    print("[*] Creating synthetic data...")
    # Create data that should trigger DL anomaly
    data = {
        "duration": [9999.0],
        "proto": [9999.0],
        "service": [9999.0],
        "orig_bytes": [999999999.0],
        "resp_bytes": [999999999.0],
        "conn_state": [9999.0],
        "orig_pkts": [99999.0],
        "resp_pkts": [99999.0],
        "history": [9999.0]
    }
    df = pd.DataFrame(data)
    
    print("[*] Running ml_service.predict_dataframe_summary...")
    summary = ml_service.predict_dataframe_summary(df)
    
    print("\n[+] Summary Result:")
    for k, v in summary.items():
        print(f"    {k}: {v}")
    
    print("\n[*] Running ml_service.predict...")
    preds = ml_service.predict(df)
    print(f"    First prediction is_dl_anomaly: {preds[0].is_dl_anomaly}")
    print(f"    Type of is_dl_anomaly: {type(preds[0].is_dl_anomaly)}")

if __name__ == "__main__":
    debug_ml_service()
