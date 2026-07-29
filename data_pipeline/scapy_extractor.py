"""
data_pipeline/scapy_extractor.py
=================================
Dual-output Scapy-based PCAP feature extractor.

Produces TWO feature sets per flow:
  1. 19 Zeek/TON-IoT features — consumed by XGBoost (existing model)
  2. 78 CIC-IDS2018 features  — consumed by DL autoencoder (existing model)

Both sets are returned in the same DataFrame so downstream callers can
route features to the correct model without re-parsing the PCAP.

CIC feature names match exactly what dl_anomaly_pipeline.pt was trained on.
"""

import os
import math
import numpy as np
import pandas as pd
import logging
from collections import defaultdict
from scapy.all import rdpcap, IP, TCP, UDP, Raw

logging.getLogger("scapy.runtime").setLevel(logging.ERROR)

# ─── Zeek / TON-IoT categorical maps ──────────────────────────────────────────
_PROTO_MAP      = {"icmp": 0, "tcp": 1, "udp": 2}
_SERVICE_MAP    = {"-": 0, "dns": 1, "ftp": 2, "ftp-data": 3, "http": 4,
                   "irc": 5, "smtp": 6, "ssh": 7, "ssl": 8, "other": 9}
_CONN_STATE_MAP = {"OTH": 0, "REJ": 1, "RSTO": 2, "RSTOS0": 3, "RSTR": 4,
                   "RSTRH": 5, "S0": 6, "S1": 7, "S2": 8, "S3": 9,
                   "SF": 10, "SH": 11, "SHR": 12}

_HISTORY_COMMON = {
    "": 0, "D": 1, "Dd": 2, "S": 3, "SA": 4, "ShADadFf": 5,
    "ShADadfF": 6, "ShADadFfR": 7, "ShADadR": 8, "ShADadfFR": 9,
}


def _encode_history(h: str) -> int:
    if not h:
        return 0
    if h in _HISTORY_COMMON:
        return _HISTORY_COMMON[h]
    return abs(hash(h)) % 1000 + 10


def _encode_cat(val, mapping: dict, default: int = 0) -> int:
    return mapping.get(str(val), default)


# ─── CIC stat helpers ─────────────────────────────────────────────────────────
def _safe_mean(lst):
    return float(np.mean(lst)) if lst else 0.0

def _safe_std(lst):
    return float(np.std(lst)) if len(lst) > 1 else 0.0

def _safe_max(lst):
    return float(max(lst)) if lst else 0.0

def _safe_min(lst):
    return float(min(lst)) if lst else 0.0

def _iat_list(timestamps):
    """Compute inter-arrival times from a sorted timestamp list."""
    if len(timestamps) < 2:
        return []
    ts = sorted(timestamps)
    return [ts[i+1] - ts[i] for i in range(len(ts)-1)]


# ─── Main extractor ────────────────────────────────────────────────────────────
def extract_zeek_features_from_pcap(pcap_path):
    """
    Parse a PCAP and return a DataFrame with BOTH feature sets:
      - 19 Zeek/TON-IoT columns (for XGBoost)
      - 78 CIC-IDS2018 columns  (for DL autoencoder, prefixed 'cic__')
      - 5  metadata columns     (id.orig_h, id.resp_h, id.orig_p, id.resp_p, ts)

    The caller can select the appropriate columns per model.
    """
    print(f"[*] High-Precision extraction from {pcap_path}...")

    # Per-flow accumulators
    flows = defaultdict(lambda: {
        # Zeek state
        "ts_start": None, "ts_end": None,
        "orig_bytes": 0, "resp_bytes": 0,
        "orig_pkts": 0,  "resp_pkts": 0,
        "history": "", "proto": "tcp", "service": "-", "conn_state": "S0",
        "o_syn": False, "r_syn": False,
        "o_fin": False, "r_fin": False,
        "o_rst": False, "r_rst": False,
        "o_ack": False, "r_ack": False,
        # CIC accumulators
        "fwd_pkt_lens": [],      # payload lengths, forward direction
        "bwd_pkt_lens": [],      # payload lengths, backward direction
        "all_pkt_lens": [],      # all packet payload lengths
        "fwd_timestamps": [],    # packet timestamps, forward
        "bwd_timestamps": [],    # packet timestamps, backward
        "all_timestamps": [],    # all packet timestamps
        "fwd_header_lens": [],   # IP+TCP/UDP header bytes, forward
        "bwd_header_lens": [],   # IP+TCP/UDP header bytes, backward
        # Flag counts
        "fin_cnt": 0, "syn_cnt": 0, "rst_cnt": 0,
        "psh_cnt": 0, "ack_cnt": 0, "urg_cnt": 0,
        "cwe_cnt": 0, "ece_cnt": 0,
        "fwd_psh_cnt": 0, "bwd_psh_cnt": 0,
        "fwd_urg_cnt": 0, "bwd_urg_cnt": 0,
        # Init window sizes
        "init_fwd_win": 0, "init_bwd_win": 0,
        "init_fwd_win_set": False, "init_bwd_win_set": False,
        # Active / Idle (simplified: treat each gap > 1 s as idle boundary)
        "active_starts": [],
        "idle_gaps": [],
        "last_ts": None,
        # Forward data packets (packets with payload > 0)
        "fwd_act_data_pkts": 0,
        # Destination port
        "dst_port": 0,
        # Protocol int (CIC: 6=TCP, 17=UDP, 1=ICMP)
        "proto_int": 6,
    })

    try:
        pkts = rdpcap(str(pcap_path))
    except Exception as e:
        print(f"[!] PCAP Error: {e}")
        return pd.DataFrame()

    for p in pkts:
        if not p.haslayer(IP):
            continue

        is_tcp = p.haslayer(TCP)
        is_udp = p.haslayer(UDP)
        proto_str = "tcp" if is_tcp else ("udp" if is_udp else "icmp")
        src, dst = p[IP].src, p[IP].dst
        sport = p.sport if (is_tcp or is_udp) else 0
        dport = p.dport if (is_tcp or is_udp) else 0

        key     = (src, dst, sport, dport, proto_str)
        rev_key = (dst, src, dport, sport, proto_str)

        if key in flows:
            active_key, is_orig = key, True
        elif rev_key in flows:
            active_key, is_orig = rev_key, False
        else:
            active_key, is_orig = key, True
            f0 = flows[active_key]
            f0["ts_start"]  = float(p.time)
            f0["proto"]     = proto_str
            f0["dst_port"]  = dport
            f0["proto_int"] = 6 if is_tcp else (17 if is_udp else 1)
            # Service detection
            if   dport == 80  or sport == 80:  f0["service"] = "http"
            elif dport == 443 or sport == 443: f0["service"] = "ssl"
            elif dport == 53  or sport == 53:  f0["service"] = "dns"
            elif dport == 22  or sport == 22:  f0["service"] = "ssh"
            elif dport == 21  or sport == 21:  f0["service"] = "ftp"

        f = flows[active_key]
        ts = float(p.time)
        f["ts_end"] = ts
        f["all_timestamps"].append(ts)

        # ── Payload length ────────────────────────────────────────────────
        raw_len = len(p.getlayer(Raw)) if p.haslayer(Raw) else 0

        # ── Header length (IP hdr + transport hdr) ────────────────────────
        ip_hdr_len = p[IP].ihl * 4 if p.haslayer(IP) else 20
        if is_tcp:
            trans_hdr_len = p[TCP].dataofs * 4
        elif is_udp:
            trans_hdr_len = 8
        else:
            trans_hdr_len = 8
        hdr_len = ip_hdr_len + trans_hdr_len

        # ── Active/Idle tracking ───────────────────────────────────────────
        if f["last_ts"] is not None:
            gap = ts - f["last_ts"]
            if gap > 1.0:
                f["idle_gaps"].append(gap)
            else:
                if not f["active_starts"]:
                    f["active_starts"].append(gap)
                else:
                    f["active_starts"][-1] += gap
        f["last_ts"] = ts

        if is_orig:
            f["orig_pkts"]  += 1
            f["orig_bytes"] += raw_len
            f["fwd_pkt_lens"].append(raw_len)
            f["fwd_timestamps"].append(ts)
            f["fwd_header_lens"].append(hdr_len)
            if raw_len > 0:
                f["fwd_act_data_pkts"] += 1
        else:
            f["resp_pkts"]  += 1
            f["resp_bytes"] += raw_len
            f["bwd_pkt_lens"].append(raw_len)
            f["bwd_timestamps"].append(ts)
            f["bwd_header_lens"].append(hdr_len)

        f["all_pkt_lens"].append(raw_len)

        # ── TCP flags ──────────────────────────────────────────────────────
        if is_tcp:
            flags_int = int(p[TCP].flags)
            fin = bool(flags_int & 0x01)
            syn = bool(flags_int & 0x02)
            rst = bool(flags_int & 0x04)
            psh = bool(flags_int & 0x08)
            ack = bool(flags_int & 0x10)
            urg = bool(flags_int & 0x20)
            ece = bool(flags_int & 0x40)
            cwe = bool(flags_int & 0x80)

            if fin: f["fin_cnt"] += 1
            if syn: f["syn_cnt"] += 1
            if rst: f["rst_cnt"] += 1
            if psh: f["psh_cnt"] += 1
            if ack: f["ack_cnt"] += 1
            if urg: f["urg_cnt"] += 1
            if ece: f["ece_cnt"] += 1
            if cwe: f["cwe_cnt"] += 1

            if is_orig:
                if psh: f["fwd_psh_cnt"] += 1
                if urg: f["fwd_urg_cnt"] += 1
            else:
                if psh: f["bwd_psh_cnt"] += 1
                if urg: f["bwd_urg_cnt"] += 1

            # Init window bytes (first SYN packet)
            if syn and not ack:
                if is_orig and not f["init_fwd_win_set"]:
                    f["init_fwd_win"] = p[TCP].window
                    f["init_fwd_win_set"] = True
                elif not is_orig and not f["init_bwd_win_set"]:
                    f["init_bwd_win"] = p[TCP].window
                    f["init_bwd_win_set"] = True

            # Zeek history + state machine
            h = ""
            flags_str = str(p[TCP].flags)
            if "S" in flags_str:
                h += "S"
                if is_orig: f["o_syn"] = True
                else:       f["r_syn"] = True
            if "F" in flags_str:
                h += "F"
                if is_orig: f["o_fin"] = True
                else:       f["r_fin"] = True
            if "R" in flags_str:
                h += "R"
                if is_orig: f["o_rst"] = True
                else:       f["r_rst"] = True
            if "A" in flags_str:
                if not h: h += "A"
                if is_orig: f["o_ack"] = True
                else:       f["r_ack"] = True
            if "P" in flags_str:
                h += "D"
            f["history"] += h if is_orig else h.lower()

            # Conn state
            if   f["o_rst"]:                     f["conn_state"] = "REJ" if not f["r_syn"] else "RSTO"
            elif f["r_rst"]:                     f["conn_state"] = "RSTR"
            elif f["o_fin"] and f["r_fin"]:      f["conn_state"] = "SF"
            elif f["o_fin"] and not f["r_fin"]:  f["conn_state"] = "S2"
            elif f["r_fin"] and not f["o_fin"]:  f["conn_state"] = "S3"
            elif f["r_syn"] and f["o_ack"]:      f["conn_state"] = "S1"
            elif f["o_syn"] and not f["r_syn"]:  f["conn_state"] = "S0"

    if not flows:
        print("[!] No flows extracted.")
        return pd.DataFrame()

    rows = []
    for key, f in flows.items():
        ts_start  = f["ts_start"] or 0.0
        ts_end    = f["ts_end"]   or ts_start
        duration  = max(0.0, ts_end - ts_start)
        dur_us    = duration * 1_000_000  # CIC uses microseconds for duration

        hist_str  = f["history"][:15]
        fwd_lens  = f["fwd_pkt_lens"]
        bwd_lens  = f["bwd_pkt_lens"]
        all_lens  = f["all_pkt_lens"]
        fwd_ts    = sorted(f["fwd_timestamps"])
        bwd_ts    = sorted(f["bwd_timestamps"])
        all_ts    = sorted(f["all_timestamps"])

        fwd_iat   = _iat_list(fwd_ts)
        bwd_iat   = _iat_list(bwd_ts)
        flow_iat  = _iat_list(all_ts)

        n_fwd     = len(fwd_lens)
        n_bwd     = len(bwd_lens)
        n_all     = len(all_lens)

        # Bytes/s and pkts/s — avoid div by zero
        flow_byts_s = (sum(all_lens) / duration) if duration > 0 else 0.0
        flow_pkts_s = (n_all / duration)          if duration > 0 else 0.0
        fwd_pkts_s  = (n_fwd / duration)          if duration > 0 else 0.0
        bwd_pkts_s  = (n_bwd / duration)          if duration > 0 else 0.0

        fwd_hdr_sum = sum(f["fwd_header_lens"])
        bwd_hdr_sum = sum(f["bwd_header_lens"])

        # Segment size avg = pkt len mean (CICFlowMeter definition)
        fwd_seg_avg = _safe_mean(fwd_lens)
        bwd_seg_avg = _safe_mean(bwd_lens)
        fwd_seg_min = _safe_min(fwd_lens)

        # Active / Idle windows
        active_list = f["active_starts"]
        idle_list   = f["idle_gaps"]

        # Down/Up ratio
        down_up = (n_bwd / n_fwd) if n_fwd > 0 else 0.0

        pkt_size_avg = _safe_mean(all_lens)

        # Pkt len variance
        pkt_var = float(np.var(all_lens)) if all_lens else 0.0

        # ── Zeek row ─────────────────────────────────────────────────────
        zeek = {
            "duration"          : round(duration, 6),
            "proto"             : _encode_cat(f["proto"],      _PROTO_MAP,      1),
            "service"           : _encode_cat(f["service"],    _SERVICE_MAP,    0),
            "orig_bytes"        : float(f["orig_bytes"]),
            "resp_bytes"        : float(f["resp_bytes"]),
            "conn_state"        : _encode_cat(f["conn_state"], _CONN_STATE_MAP, 6),
            "orig_pkts"         : float(n_fwd),
            "resp_pkts"         : float(n_bwd),
            "history"           : _encode_history(hist_str),
            # Protocol-specific (zero-filled — not extractable from raw PCAP)
            "query_len"         : 0.0, "qtype_name": 0.0, "rcode_name": 0.0,
            "method"            : 0.0, "status_code": 0.0,
            "request_body_len"  : 0.0, "response_body_len": 0.0,
            "version"           : 0.0, "cipher": 0.0, "resumed": 0.0,
        }

        # ── CIC row (78 features — exact names from DL model) ─────────────
        cic = {
            "Dst Port"          : float(f["dst_port"]),
            "Protocol"          : float(f["proto_int"]),
            "Flow Duration"     : dur_us,
            "Tot Fwd Pkts"      : float(n_fwd),
            "Tot Bwd Pkts"      : float(n_bwd),
            "TotLen Fwd Pkts"   : float(sum(fwd_lens)),
            "TotLen Bwd Pkts"   : float(sum(bwd_lens)),
            "Fwd Pkt Len Max"   : _safe_max(fwd_lens),
            "Fwd Pkt Len Min"   : _safe_min(fwd_lens),
            "Fwd Pkt Len Mean"  : _safe_mean(fwd_lens),
            "Fwd Pkt Len Std"   : _safe_std(fwd_lens),
            "Bwd Pkt Len Max"   : _safe_max(bwd_lens),
            "Bwd Pkt Len Min"   : _safe_min(bwd_lens),
            "Bwd Pkt Len Mean"  : _safe_mean(bwd_lens),
            "Bwd Pkt Len Std"   : _safe_std(bwd_lens),
            "Flow Byts/s"       : flow_byts_s,
            "Flow Pkts/s"       : flow_pkts_s,
            "Flow IAT Mean"     : _safe_mean(flow_iat),
            "Flow IAT Std"      : _safe_std(flow_iat),
            "Flow IAT Max"      : _safe_max(flow_iat),
            "Flow IAT Min"      : _safe_min(flow_iat),
            "Fwd IAT Tot"       : float(sum(fwd_iat)),
            "Fwd IAT Mean"      : _safe_mean(fwd_iat),
            "Fwd IAT Std"       : _safe_std(fwd_iat),
            "Fwd IAT Max"       : _safe_max(fwd_iat),
            "Fwd IAT Min"       : _safe_min(fwd_iat),
            "Bwd IAT Tot"       : float(sum(bwd_iat)),
            "Bwd IAT Mean"      : _safe_mean(bwd_iat),
            "Bwd IAT Std"       : _safe_std(bwd_iat),
            "Bwd IAT Max"       : _safe_max(bwd_iat),
            "Bwd IAT Min"       : _safe_min(bwd_iat),
            "Fwd PSH Flags"     : float(f["fwd_psh_cnt"]),
            "Bwd PSH Flags"     : float(f["bwd_psh_cnt"]),
            "Fwd URG Flags"     : float(f["fwd_urg_cnt"]),
            "Bwd URG Flags"     : float(f["bwd_urg_cnt"]),
            "Fwd Header Len"    : float(fwd_hdr_sum),
            "Bwd Header Len"    : float(bwd_hdr_sum),
            "Fwd Pkts/s"        : fwd_pkts_s,
            "Bwd Pkts/s"        : bwd_pkts_s,
            "Pkt Len Min"       : _safe_min(all_lens),
            "Pkt Len Max"       : _safe_max(all_lens),
            "Pkt Len Mean"      : _safe_mean(all_lens),
            "Pkt Len Std"       : _safe_std(all_lens),
            "Pkt Len Var"       : pkt_var,
            "FIN Flag Cnt"      : float(f["fin_cnt"]),
            "SYN Flag Cnt"      : float(f["syn_cnt"]),
            "RST Flag Cnt"      : float(f["rst_cnt"]),
            "PSH Flag Cnt"      : float(f["psh_cnt"]),
            "ACK Flag Cnt"      : float(f["ack_cnt"]),
            "URG Flag Cnt"      : float(f["urg_cnt"]),
            "CWE Flag Count"    : float(f["cwe_cnt"]),
            "ECE Flag Cnt"      : float(f["ece_cnt"]),
            "Down/Up Ratio"     : down_up,
            "Pkt Size Avg"      : pkt_size_avg,
            "Fwd Seg Size Avg"  : fwd_seg_avg,
            "Bwd Seg Size Avg"  : bwd_seg_avg,
            # Bulk rate stats — CICFlowMeter computes these over bulk sequences;
            # approximated as 0 here (packets rarely form bulk in raw PCAPs)
            "Fwd Byts/b Avg"    : 0.0,
            "Fwd Pkts/b Avg"    : 0.0,
            "Fwd Blk Rate Avg"  : 0.0,
            "Bwd Byts/b Avg"    : 0.0,
            "Bwd Pkts/b Avg"    : 0.0,
            "Bwd Blk Rate Avg"  : 0.0,
            # Subflow = single-subflow approximation (same as total)
            "Subflow Fwd Pkts"  : float(n_fwd),
            "Subflow Fwd Byts"  : float(sum(fwd_lens)),
            "Subflow Bwd Pkts"  : float(n_bwd),
            "Subflow Bwd Byts"  : float(sum(bwd_lens)),
            "Init Fwd Win Byts" : float(f["init_fwd_win"]),
            "Init Bwd Win Byts" : float(f["init_bwd_win"]),
            "Fwd Act Data Pkts" : float(f["fwd_act_data_pkts"]),
            "Fwd Seg Size Min"  : fwd_seg_min,
            "Active Mean"       : _safe_mean(active_list),
            "Active Std"        : _safe_std(active_list),
            "Active Max"        : _safe_max(active_list),
            "Active Min"        : _safe_min(active_list),
            "Idle Mean"         : _safe_mean(idle_list),
            "Idle Std"          : _safe_std(idle_list),
            "Idle Max"          : _safe_max(idle_list),
            "Idle Min"          : _safe_min(idle_list),
        }

        # ── Metadata ──────────────────────────────────────────────────────
        meta = {
            "id.orig_h": key[0], "id.resp_h": key[1],
            "id.orig_p": key[2], "id.resp_p": key[3],
            "ts"       : ts_start,
        }

        rows.append({**zeek, **cic, **meta})

    df = pd.DataFrame(rows)

    # Sanitise CIC columns: replace Inf/NaN with 0
    cic_cols = list(cic.keys())
    df[cic_cols] = df[cic_cols].replace([float("inf"), float("-inf")], 0.0).fillna(0.0)

    print(
        f"[+] Extracted {len(df)} flows. Feature sample:\n"
        f"{df[['proto','service','conn_state','history','orig_pkts','resp_pkts','duration']].head()}"
    )
    return df
