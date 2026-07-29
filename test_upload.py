import requests

def test_upload():
    url = "http://127.0.0.1:8000/threat/analyze/upload"
    file_path = "demo_threat_data.csv"
    
    print(f"[*] Uploading {file_path} to {url}...")
    
    try:
        with open(file_path, "rb") as f:
            files = {"file": (file_path, f, "text/csv")}
            response = requests.post(url, files=files)
            
        response.raise_for_status()
        result = response.json()
        
        print("\n[+] Analysis Result:")
        print(f"    Total Records : {result['total_records']}")
        print(f"    Attack Count  : {result['attack_count']}")
        print(f"    Anomaly Count : {result['anomaly_count']}")
        print(f"    DL Anom Count : {result.get('dl_anomaly_count', 'N/A')}")
        print(f"    Model Engine  : {result['model_engine']}")
        
        print("\n[+] Sample Predictions (first 5):")
        for i, pred in enumerate(result['predictions'][:5]):
            print(f"    Row {i}: XGB={pred['threat_label']} (conf={pred['confidence']}), "
                  f"DL_Anom={pred.get('is_dl_anomaly')} (score={pred.get('dl_anomaly_score')})")
            
    except Exception as e:
        print(f"[!] Error: {e}")
        if hasattr(e, 'response') and e.response:
            print(f"    Response: {e.response.text}")

if __name__ == "__main__":
    test_upload()
