import pandas as pd
import numpy as np

def create_demo_data():
    print("[*] Generating new demo test data...")
    
    # 1. Zeek Features (19 used by XGBoost)
    zeek_cols = [
        "ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p",
        "proto", "service", "duration", "orig_bytes", "resp_bytes",
        "conn_state", "local_orig", "local_resp", "missed_bytes",
        "history", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes"
    ]
    
    # 2. CIC Features (78 used by DL Autoencoder)
    # Note: I'll include the 78 standard CIC IDS 2018 column names
    cic_cols = [
        "Dst Port", "Protocol", "Flow Duration", "Tot Fwd Pkts", "Tot Bwd Pkts",
        "TotLen Fwd Pkts", "TotLen Bwd Pkts", "Fwd Pkt Len Max", "Fwd Pkt Len Min",
        "Fwd Pkt Len Mean", "Fwd Pkt Len Std", "Bwd Pkt Len Max", "Bwd Pkt Len Min",
        "Bwd Pkt Len Mean", "Bwd Pkt Len Std", "Flow Byts/s", "Flow Pkts/s",
        "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
        "Fwd IAT Tot", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
        "Bwd IAT Tot", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
        "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
        "Fwd Header Len", "Bwd Header Len", "Fwd Pkts/s", "Bwd Pkts/s",
        "Pkt Len Min", "Pkt Len Max", "Pkt Len Mean", "Pkt Len Std", "Pkt Len Var",
        "FIN Flag Cnt", "SYN Flag Cnt", "RST Flag Cnt", "PSH Flag Cnt", "ACK Flag Cnt",
        "URG Flag Cnt", "CWE Flag Count", "ECE Flag Cnt", "Down/Up Ratio",
        "Pkt Size Avg", "Fwd Seg Size Avg", "Bwd Seg Size Avg", "Fwd Byts/b Avg",
        "Fwd Pkts/b Avg", "Fwd Blk Rate Avg", "Bwd Byts/b Avg", "Bwd Pkts/b Avg",
        "Bwd Blk Rate Avg", "Subflow Fwd Pkts", "Subflow Fwd Byts", "Subflow Bwd Pkts",
        "Subflow Bwd Byts", "Init Fwd Win Byts", "Init Bwd Win Byts", "Fwd Act Data Pkts",
        "Fwd Seg Size Min", "Active Mean", "Active Std", "Active Max", "Active Min",
        "Idle Mean", "Idle Std", "Idle Max", "Idle Min"
    ]
    
    all_cols = list(set(zeek_cols + cic_cols))
    num_rows = 50
    
    data = []
    for i in range(num_rows):
        row = {}
        is_anomaly = (i >= 40)
        # Fill with random but plausible data
        for col in all_cols:
            if i == 0: # Force Row 0 to be "empty" to match PCAP placeholder behavior
                row[col] = 0
                continue
                
            if col in ["proto", "service", "conn_state", "history"]:
                row[col] = "tcp" if i % 2 == 0 else "udp"
            elif col in ["id.orig_h", "id.resp_h"]:
                row[col] = f"192.168.1.{i+10}"
            elif "bytes" in col or "Pkts" in col or "Len" in col or "Duration" in col:
                # Use ultra-realistic tight ranges for benign
                if not is_anomaly:
                    row[col] = np.random.uniform(0, 2) # Very low for benign
                else:
                    row[col] = np.random.uniform(1000, 5000) # High for anomaly
            else:
                row[col] = np.random.uniform(0, 1)
        data.append(row)
        
    df = pd.DataFrame(data)
    output_file = "demo_threat_data.csv"
    df.to_csv(output_file, index=False)
    print(f"[+] Created {output_file} with {num_rows} rows.")

if __name__ == "__main__":
    create_demo_data()
