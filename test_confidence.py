import sys
sys.path.insert(0, r'd:\AntiG')

from data_pipeline.scapy_extractor import extract_zeek_features_from_pcap
from inference import predict_threat

MODEL_FEATURES = [
    "duration", "proto", "service", "orig_bytes", "resp_bytes", "conn_state",
    "orig_pkts", "resp_pkts", "history",
    "query_len", "qtype_name", "rcode_name",
    "method", "status_code", "request_body_len", "response_body_len",
    "version", "cipher", "resumed",
]

df = extract_zeek_features_from_pcap(r'd:\AntiG\sample_traffic.pcap')
feature_df = df[[c for c in MODEL_FEATURES if c in df.columns]]

results = predict_threat(feature_df)

confs  = [r["confidence"]    for r in results]
labels = [r["threat_label"]  for r in results]

print(f"\nFlows analysed : {len(results)}")
print(f"Min confidence : {min(confs)*100:.1f}%")
print(f"Max confidence : {max(confs)*100:.1f}%")
print(f"Unique conf values: {len(set(round(c,3) for c in confs))}")
print(f"Label set      : {set(labels)}")
print()
print("First 10 predictions:")
for i, r in enumerate(results[:10]):
    row = feature_df.iloc[i]
    print(
        f"  [{i}] label={r['threat_label']:8s}  "
        f"conf={r['confidence']*100:5.1f}%  "
        f"proto={row['proto']}  svc={row['service']}  "
        f"state={row['conn_state']}  pkts={row['orig_pkts']}"
    )
