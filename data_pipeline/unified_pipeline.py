"""
data_pipeline/unified_pipeline.py
--------------------------------
Orchestration layer for "Option 2" feature engineering.
Combines Zeek (TON-IoT) and CICFlowMeter (CIC-IDS2018) features 
by matching the 5-tuple flow ID and timestamp.
"""

import os
import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

# Import existing Zeek parser
from data_pipeline.zeek_parser import _read_log, _extract_features_from_conn

logger = logging.getLogger(__name__)

class UnifiedPipeline:
    def __init__(self, zeek_logs_dir: Optional[Path] = None):
        self.zeek_logs_dir = zeek_logs_dir
        
    def create_flow_id(self, df: pd.DataFrame, 
                       src_ip='id.orig_h', dst_ip='id.resp_h', 
                       src_p='id.orig_p', dst_p='id.resp_p', 
                       proto='proto') -> pd.Series:
        """Creates a consistent flow ID string for joining."""
        # Ensure IPs and Ports are sorted to handle bidirectional flows consistently
        # But for network logs, orig/resp is usually enough.
        return (
            df[src_ip].astype(str) + "-" + 
            df[dst_ip].astype(str) + "-" + 
            df[src_p].astype(str) + "-" + 
            df[dst_p].astype(str) + "-" + 
            df[proto].astype(str)
        )

    def extract_ton_iot_features(self, conn_log_path: Path) -> pd.DataFrame:
        """Extracts the 21 TON-IoT features from Zeek logs."""
        if not conn_log_path.exists():
            logger.error(f"Zeek conn.log not found at {conn_log_path}")
            return pd.DataFrame()

        df = _read_log(conn_log_path)
        if df.empty:
            return pd.DataFrame()

        # We need the 5-tuple for merging, plus the features
        essential_cols = ['ts', 'id.orig_h', 'id.resp_h', 'id.orig_p', 'id.resp_p', 'proto']
        ton_features = [
            "duration", "proto", "service", "orig_bytes", "resp_bytes", 
            "conn_state", "orig_pkts", "resp_pkts", "history"
        ]
        
        # Filter and extract
        keep_cols = list(set(essential_cols + ton_features))
        df_filtered = df[[c for c in keep_cols if c in df.columns]].copy()
        
        # Create Flow ID for merging
        df_filtered['flow_id'] = self.create_flow_id(df_filtered)
        
        return df_filtered

    def extract_cic_features(self, pcap_path: Path) -> pd.DataFrame:
        """
        Extracts 80 features using CICFlowMeter.
        Note: This requires 'cicflowmeter' python package or a call to the Java jar.
        """
        logger.info(f"Extracting CIC features from {pcap_path}...")
        
        # Placeholder for real extraction logic
        # In a real implementation, you would run:
        # from cicflowmeter.sniffer import create_sniffer
        # Or call the CLI tool
        
        # For now, we will return an empty DF or mock if pcap doesn't exist
        # This is where the 'straightforward Java tool' or python wrapper goes.
        return pd.DataFrame()

    def merge_and_predict(self, pcap_path: Path, zeek_logs_dir: Path):
        """
        The full Option 2 workflow.
        """
        # 1. Run Zeek (external command)
        # 2. Run CICFlowMeter (external command or library)
        
        # 3. Load results
        ton_df = self.extract_ton_iot_features(zeek_logs_dir / "conn.log")
        cic_df = self.extract_cic_features(pcap_path)
        
        if ton_df.empty or cic_df.empty:
            logger.warning("One of the extraction pipelines returned no data.")
            # Fallback: process whatever we have
            return ton_df if not ton_df.empty else cic_df

        # 4. Merge on flow_id and timestamp
        # Using merge_asof because timestamps might vary by milliseconds between tools
        ton_df['ts_dt'] = pd.to_datetime(ton_df['ts'], unit='s')
        cic_df['ts_dt'] = pd.to_datetime(cic_df['timestamp']) # assuming cic uses 'timestamp'
        
        merged = pd.merge_asof(
            ton_df.sort_values('ts_dt'),
            cic_df.sort_values('ts_dt'),
            on='ts_dt',
            by='flow_id',
            direction='nearest',
            tolerance=pd.Timedelta('1s')
        )
        
        return merged

if __name__ == "__main__":
    # Test stub
    logging.basicConfig(level=logging.INFO)
    pipeline = UnifiedPipeline()
    print("Unified Pipeline Initialized.")
