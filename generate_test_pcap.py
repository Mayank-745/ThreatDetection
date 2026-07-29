import os
import random
import logging
logging.getLogger("scapy.runtime").setLevel(logging.ERROR)

from scapy.all import Ether, IP, TCP, Raw, wrpcap

def generate_pcap(filename="big_test_traffic.pcap", num_flows=500):
    print(f"[*] Generating High-Fidelity {filename}...")
    pkts = []
    eth = Ether(src="00:11:22:33:44:55", dst="ff:ff:ff:ff:ff:ff")

    def handshake(src, dst, sp, dp):
        # 3-Way Handshake
        pkts.append(eth/IP(src=src, dst=dst)/TCP(sport=sp, dport=dp, flags="S"))
        pkts.append(eth/IP(src=dst, dst=src)/TCP(sport=dp, dport=sp, flags="SA"))
        pkts.append(eth/IP(src=src, dst=dst)/TCP(sport=sp, dport=dp, flags="A"))

    def close_conn(src, dst, sp, dp):
        pkts.append(eth/IP(src=src, dst=dst)/TCP(sport=sp, dport=dp, flags="FA"))
        pkts.append(eth/IP(src=dst, dst=src)/TCP(sport=dp, dport=sp, flags="FA"))
        pkts.append(eth/IP(src=src, dst=dst)/TCP(sport=sp, dport=dp, flags="A"))

    # 1. Normal Traffic
    print("[>] Adding Normal Traffic...")
    for _ in range(200):
        s, d = f"192.168.1.{random.randint(10,50)}", f"104.26.{random.randint(1,254)}.{random.randint(1,254)}"
        sp, dp = random.randint(1024, 65535), 443
        handshake(s, d, sp, dp)
        pkts.append(eth/IP(src=s, dst=d)/TCP(sport=sp, dport=dp, flags="PA")/Raw(load="X"*500))
        close_conn(s, d, sp, dp)

    # 2. Scanning (Low Confidence expected)
    print("[>] Adding Scanning...")
    scanner = "192.168.1.99"
    for i in range(1, 20):
        target = f"192.168.1.{i}"
        for port in [22, 80, 443]:
            # Stealth SYN scan (no completion)
            pkts.append(eth/IP(src=scanner, dst=target)/TCP(sport=random.randint(1024, 65535), dport=port, flags="S"))

    # 3. DoS SYN Flood (High Confidence)
    print("[>] Adding DoS Attack...")
    target = "192.168.1.10"
    for _ in range(2000):
        src = f"{random.randint(1,254)}.{random.randint(1,254)}.{random.randint(1,254)}.{random.randint(1,254)}"
        pkts.append(eth/IP(src=src, dst=target)/TCP(sport=random.randint(1024,65535), dport=80, flags="S"))

    # 4. Data Exfiltration (High Confidence now with proper flow)
    print("[>] Adding Data Exfiltration...")
    s, d = "192.168.1.15", "203.0.113.5"
    sp, dp = 54321, 443
    handshake(s, d, sp, dp)
    for _ in range(50):
        pkts.append(eth/IP(src=s, dst=d)/TCP(sport=sp, dport=dp, flags="PA")/Raw(load="A"*1400))
    close_conn(s, d, sp, dp)

    print(f"[*] Total packets: {len(pkts)}")
    wrpcap(filename, pkts)
    print(f"[OK] File saved: {filename}")

if __name__ == "__main__":
    generate_pcap()
