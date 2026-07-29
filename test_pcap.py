import requests

def test_pcap():
    url = "http://127.0.0.1:8000/traffic/analyze-pcap"
    file_path = "sample_traffic.pcap"
    
    print(f"[*] Uploading {file_path} to {url}...")
    
    try:
        with open(file_path, "rb") as f:
            files = {"file": (file_path, f, "application/vnd.tcpdump.pcap")}
            response = requests.post(url, files=files)
            
        response.raise_for_status()
        result = response.json()
        
        print(f"\n[+] Analysis Result ({len(result)} flows):")
        
        print("\n[+] Sample Verdicts (first 3):")
        for i, v in enumerate(result[:3]):
            print(f"    Flow {i}: {v['flow_id']}")
            print(f"      XGBoost     : {v['xgboost']['threat_label']} ({v['xgboost']['confidence']})")
            print(f"      Autoencoder : Anom={v['autoencoder']['is_dl_anomaly']} (score={v['autoencoder']['dl_anomaly_score']})")
            print(f"      Final       : {v['final_verdict']} (Sev: {v['severity']})")
            
    except Exception as e:
        print(f"[!] Error: {e}")
        if hasattr(e, 'response') and e.response:
            print(f"    Response: {e.response.text}")

if __name__ == "__main__":
    test_pcap()
