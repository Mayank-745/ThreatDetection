import requests
import pandas as pd
import json

def test_analyze():
    url = "http://127.0.0.1:8000/threat/analyze"
    
    # Read sample data
    df = pd.read_csv("frontend_test_sample.csv", nrows=5)
    
    # Convert to list of dicts
    records = df.to_dict(orient="records")
    
    # Prepare request body
    payload = {
        "records": records
    }
    
    print(f"[*] Sending {len(records)} records to {url}...")
    
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        result = response.json()
        
        print("\n[+] Analysis Result:")
        print(f"    Total Records : {result['total_records']}")
        print(f"    Attack Count  : {result['attack_count']}")
        print(f"    Anomaly Count : {result['anomaly_count']}")
        print(f"    Model Engine  : {result['model_engine']}")
        
        print("\n[+] Sample Predictions (first 2):")
        for i, pred in enumerate(result['predictions'][:2]):
            print(f"    Record {i}:")
            print(f"      Label         : {pred['threat_label']}")
            print(f"      Confidence    : {pred['confidence']}")
            print(f"      Is Anomaly    : {pred['is_anomaly']}")
            print(f"      DL Anom Score : {pred.get('dl_anomaly_score')}")
            print(f"      Is DL Anomaly : {pred.get('is_dl_anomaly')}")
            print(f"      DL Arch       : {pred.get('dl_arch')}")
            
    except Exception as e:
        print(f"[!] Error: {e}")
        if hasattr(e, 'response') and e.response:
            print(f"    Response: {e.response.text}")

if __name__ == "__main__":
    test_analyze()
