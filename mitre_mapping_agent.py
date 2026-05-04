"""
MITRE Mapping Agent
===================
Maps detected attack types to MITRE ATT&CK techniques.

Output per match:
  - Technique ID
  - Technique Name
  - Description

Usage:
    python mitre_mapping_agent.py
    python mitre_mapping_agent.py --attack "SQL Injection"
    python mitre_mapping_agent.py --attack "Brute Force" --json
"""

import argparse
import json
from typing import Optional

# ---------------------------------------------------------------------------
# MITRE ATT&CK Knowledge Base
# ---------------------------------------------------------------------------
# Each entry maps one or more attack-type keywords to the corresponding
# ATT&CK technique record.  Keywords are stored lower-case for case-insensitive
# matching.
# ---------------------------------------------------------------------------

MITRE_DB: list[dict] = [
    # ── Initial Access ────────────────────────────────────────────────────
    {
        "id": "T1190",
        "name": "Exploit Public-Facing Application",
        "tactic": "Initial Access",
        "keywords": ["sql injection", "sqli", "web exploit", "rce", "remote code execution",
                     "command injection", "xxe", "xml injection", "xpath injection"],
        "description": (
            "Adversaries exploit weaknesses in an internet-facing application "
            "to gain initial access to a system. This includes SQL injection, "
            "command injection, XXE, and other web-application vulnerabilities."
        ),
    },
    {
        "id": "T1133",
        "name": "External Remote Services",
        "tactic": "Initial Access",
        "keywords": ["vpn abuse", "rdp exploit", "citrix exploit", "remote service"],
        "description": (
            "Adversaries leverage external-facing remote services such as VPNs, "
            "Citrix, or exposed RDP to gain initial access or persistence."
        ),
    },
    {
        "id": "T1566",
        "name": "Phishing",
        "tactic": "Initial Access",
        "keywords": ["phishing", "spear phishing", "spearphishing", "email attack",
                     "malicious attachment", "malicious link"],
        "description": (
            "Adversaries send phishing messages containing malicious links or "
            "attachments to trick users into revealing credentials or executing "
            "malware."
        ),
    },
    # ── Credential Access ─────────────────────────────────────────────────
    {
        "id": "T1110",
        "name": "Brute Force",
        "tactic": "Credential Access",
        "keywords": ["brute force", "bruteforce", "password spray", "password spraying",
                     "credential stuffing", "dictionary attack"],
        "description": (
            "Adversaries try many passwords or username/password combinations "
            "to gain access to accounts. Sub-techniques include password guessing, "
            "password spraying, and credential stuffing."
        ),
    },
    {
        "id": "T1555",
        "name": "Credentials from Password Stores",
        "tactic": "Credential Access",
        "keywords": ["credential dump", "credential dumping", "password store", "keychain",
                     "lsass dump", "sam dump", "ntds dump"],
        "description": (
            "Adversaries search for common password storage locations such as the "
            "Windows SAM, LSASS memory, macOS Keychain, or browser-stored credentials."
        ),
    },
    {
        "id": "T1056",
        "name": "Input Capture",
        "tactic": "Credential Access",
        "keywords": ["keylogging", "keylogger", "input capture", "credential capture"],
        "description": (
            "Adversaries use methods of capturing user input to obtain credentials "
            "or other sensitive information, including keyloggers or web-form phishing."
        ),
    },
    # ── Execution ─────────────────────────────────────────────────────────
    {
        "id": "T1059",
        "name": "Command and Scripting Interpreter",
        "tactic": "Execution",
        "keywords": ["powershell", "cmd", "bash", "shell script", "script execution",
                     "vbscript", "jscript", "python script", "malicious script"],
        "description": (
            "Adversaries abuse command-and-script interpreters (PowerShell, Bash, "
            "Python, etc.) to execute commands, scripts, or binaries."
        ),
    },
    {
        "id": "T1204",
        "name": "User Execution",
        "tactic": "Execution",
        "keywords": ["malicious file", "user execution", "trojan", "fake installer"],
        "description": (
            "Adversaries rely on a user's actions to execute a malicious payload, "
            "such as running a disguised executable or opening a weaponised document."
        ),
    },
    # ── Persistence ───────────────────────────────────────────────────────
    {
        "id": "T1053",
        "name": "Scheduled Task / Job",
        "tactic": "Persistence",
        "keywords": ["scheduled task", "cron job", "crontab", "at job", "task scheduler"],
        "description": (
            "Adversaries use task scheduling to execute malicious code at system "
            "startup or on a recurring schedule to maintain persistence."
        ),
    },
    {
        "id": "T1547",
        "name": "Boot or Logon Autostart Execution",
        "tactic": "Persistence",
        "keywords": ["registry run key", "startup folder", "autorun", "autostart",
                     "logon script", "boot persistence"],
        "description": (
            "Adversaries configure system settings to automatically execute "
            "malicious code when the OS boots or a user logs in."
        ),
    },
    # ── Privilege Escalation ──────────────────────────────────────────────
    {
        "id": "T1068",
        "name": "Exploitation for Privilege Escalation",
        "tactic": "Privilege Escalation",
        "keywords": ["privilege escalation", "privesc", "local exploit", "kernel exploit",
                     "uac bypass", "sudo exploit"],
        "description": (
            "Adversaries exploit software vulnerabilities to gain higher levels "
            "of system privilege, such as moving from user to SYSTEM/root."
        ),
    },
    # ── Defense Evasion ───────────────────────────────────────────────────
    {
        "id": "T1027",
        "name": "Obfuscated Files or Information",
        "tactic": "Defense Evasion",
        "keywords": ["obfuscation", "obfuscated", "encoded payload", "base64 payload",
                     "packed malware", "encrypted malware"],
        "description": (
            "Adversaries make code or other content difficult to discover or analyse "
            "by encoding, encrypting, or packing payloads."
        ),
    },
    {
        "id": "T1562",
        "name": "Impair Defenses",
        "tactic": "Defense Evasion",
        "keywords": ["disable antivirus", "disable firewall", "tamper logs", "disable logging",
                     "disable defender", "evade detection"],
        "description": (
            "Adversaries disable or modify security tools to avoid detection, "
            "including disabling AV, firewall, or audit logging."
        ),
    },
    # ── Discovery ─────────────────────────────────────────────────────────
    {
        "id": "T1046",
        "name": "Network Service Discovery",
        "tactic": "Discovery",
        "keywords": ["port scan", "port scanning", "network scan", "service enumeration",
                     "nmap", "nessus scan", "host discovery"],
        "description": (
            "Adversaries scan victim networks to discover running services and "
            "open ports, helping identify attack targets and paths."
        ),
    },
    {
        "id": "T1083",
        "name": "File and Directory Discovery",
        "tactic": "Discovery",
        "keywords": ["directory traversal", "path traversal", "file enumeration",
                     "directory listing"],
        "description": (
            "Adversaries enumerate files and directories on the filesystem of a "
            "compromised host to identify sensitive files and data."
        ),
    },
    # ── Lateral Movement ──────────────────────────────────────────────────
    {
        "id": "T1021",
        "name": "Remote Services",
        "tactic": "Lateral Movement",
        "keywords": ["rdp", "remote desktop", "ssh lateral", "smb lateral",
                     "lateral movement", "pass the hash", "pass-the-hash", "pth"],
        "description": (
            "Adversaries use valid accounts to log into remote services (RDP, SSH, "
            "SMB, etc.) and move laterally through the network."
        ),
    },
    # ── Collection ────────────────────────────────────────────────────────
    {
        "id": "T1005",
        "name": "Data from Local System",
        "tactic": "Collection",
        "keywords": ["data theft", "data exfiltration local", "file theft", "sensitive data access"],
        "description": (
            "Adversaries search for and collect sensitive data stored on the local "
            "file system of a compromised host."
        ),
    },
    # ── Exfiltration ──────────────────────────────────────────────────────
    {
        "id": "T1048",
        "name": "Exfiltration Over Alternative Protocol",
        "tactic": "Exfiltration",
        "keywords": ["dns tunneling", "dns exfiltration", "icmp tunnel",
                     "data exfiltration", "exfiltration"],
        "description": (
            "Adversaries steal data by encoding it and transmitting it over "
            "alternative protocols such as DNS, ICMP, or custom channels."
        ),
    },
    # ── Impact ────────────────────────────────────────────────────────────
    {
        "id": "T1486",
        "name": "Data Encrypted for Impact",
        "tactic": "Impact",
        "keywords": ["ransomware", "encrypt files", "file encryption", "cryptolocker",
                     "wincry", "ryuk", "lockbit"],
        "description": (
            "Adversaries encrypt data on target systems to disrupt availability "
            "and leverage the encryption as leverage in extortion."
        ),
    },
    {
        "id": "T1498",
        "name": "Network Denial of Service",
        "tactic": "Impact",
        "keywords": ["dos", "ddos", "denial of service", "distributed denial",
                     "flood attack", "syn flood", "udp flood", "http flood",
                     "amplification attack"],
        "description": (
            "Adversaries perform denial-of-service attacks to degrade or block "
            "the availability of targeted resources."
        ),
    },
    {
        "id": "T1485",
        "name": "Data Destruction",
        "tactic": "Impact",
        "keywords": ["data destruction", "wiper", "disk wipe", "delete files"],
        "description": (
            "Adversaries destroy data and files on specific systems or in large "
            "numbers to interrupt availability to systems, services, and network resources."
        ),
    },
    # ── Command and Control ───────────────────────────────────────────────
    {
        "id": "T1071",
        "name": "Application Layer Protocol",
        "tactic": "Command and Control",
        "keywords": ["c2", "c&c", "command and control", "beaconing", "http c2",
                     "https c2", "dns c2", "malware callback"],
        "description": (
            "Adversaries communicate with compromised systems using application-layer "
            "protocols (HTTP, HTTPS, DNS) to blend C2 traffic with legitimate traffic."
        ),
    },
    # ── Reconnaissance ────────────────────────────────────────────────────
    {
        "id": "T1595",
        "name": "Active Scanning",
        "tactic": "Reconnaissance",
        "keywords": ["active scan", "active scanning", "vulnerability scan",
                     "web crawl", "web scraping recon"],
        "description": (
            "Adversaries actively probe victim infrastructure to gather information "
            "that can be used during targeting."
        ),
    },
    {
        "id": "T1592",
        "name": "Gather Victim Host Information",
        "tactic": "Reconnaissance",
        "keywords": ["os fingerprinting", "banner grabbing", "host enumeration",
                     "system info gathering"],
        "description": (
            "Adversaries gather detailed information about victim hosts—operating "
            "systems, hardware, software—to inform follow-on actions."
        ),
    },
    # ── Resource Development ──────────────────────────────────────────────
    {
        "id": "T1583",
        "name": "Acquire Infrastructure",
        "tactic": "Resource Development",
        "keywords": ["botnet", "c2 infrastructure", "bulletproof hosting",
                     "malicious domain", "typosquatting"],
        "description": (
            "Adversaries acquire infrastructure (domains, servers, botnets) to "
            "use during their operations."
        ),
    },
    # ── Cross-cutting / common attack names ──────────────────────────────
    {
        "id": "T1059.007",
        "name": "JavaScript",
        "tactic": "Execution",
        "keywords": ["xss", "cross site scripting", "cross-site scripting",
                     "stored xss", "reflected xss", "dom xss"],
        "description": (
            "Adversaries exploit cross-site scripting (XSS) vulnerabilities to "
            "execute malicious JavaScript in victims' browsers, enabling session "
            "hijacking, credential theft, and drive-by downloads."
        ),
    },
    {
        "id": "T1557",
        "name": "Adversary-in-the-Middle",
        "tactic": "Credential Access",
        "keywords": ["man in the middle", "mitm", "arp spoofing", "arp poisoning",
                     "dns spoofing", "ssl stripping", "on-path attack"],
        "description": (
            "Adversaries position themselves between two communicating parties to "
            "intercept or manipulate traffic, enabling credential theft or data tampering."
        ),
    },
    {
        "id": "T1134",
        "name": "Access Token Manipulation",
        "tactic": "Privilege Escalation",
        "keywords": ["token impersonation", "token manipulation", "token theft",
                     "jwt attack", "oauth abuse"],
        "description": (
            "Adversaries manipulate tokens to operate under a different user or "
            "system security context and perform actions with elevated privileges."
        ),
    },
]


# ---------------------------------------------------------------------------
# Core lookup logic
# ---------------------------------------------------------------------------

def lookup(attack_type: str) -> list[dict]:
    """
    Return a list of MITRE ATT&CK technique records that match *attack_type*.

    Matching is keyword-based and case-insensitive.  Multiple techniques may
    match a single attack description (e.g. "phishing + ransomware").

    Parameters
    ----------
    attack_type : str
        Free-text description of the detected attack.

    Returns
    -------
    list[dict]
        Each dict has keys: id, name, tactic, description.
        Empty list when no match is found.
    """
    query = attack_type.lower()
    matches: list[dict] = []
    seen_ids: set[str] = set()

    for record in MITRE_DB:
        if record["id"] in seen_ids:
            continue
        for kw in record["keywords"]:
            if kw in query:
                matches.append({
                    "id": record["id"],
                    "name": record["name"],
                    "tactic": record["tactic"],
                    "description": record["description"],
                })
                seen_ids.add(record["id"])
                break   # move to next record once matched

    return matches


def format_results(results: list[dict], attack_type: str) -> str:
    """Render lookup results as a human-readable string."""
    lines: list[str] = []
    border = "=" * 70

    lines.append(border)
    lines.append(f"  MITRE ATT&CK Mapping Results")
    lines.append(f"  Attack Type : {attack_type}")
    lines.append(border)

    if not results:
        lines.append("\n  [!] No matching MITRE ATT&CK technique found.")
        lines.append("      Try a more specific keyword (e.g. 'ransomware', 'port scan').")
        lines.append(border)
        return "\n".join(lines)

    for i, r in enumerate(results, start=1):
        lines.append(f"\n  [{i}] Technique ID   : {r['id']}")
        lines.append(f"      Technique Name : {r['name']}")
        lines.append(f"      Tactic         : {r['tactic']}")
        lines.append(f"      Description    :")

        # Word-wrap description at 65 chars
        words = r["description"].split()
        current_line = "          "
        for word in words:
            if len(current_line) + len(word) + 1 > 75:
                lines.append(current_line.rstrip())
                current_line = "          " + word + " "
            else:
                current_line += word + " "
        if current_line.strip():
            lines.append(current_line.rstrip())

    lines.append("\n" + border)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Interactive / CLI entry-point
# ---------------------------------------------------------------------------

def interactive_mode() -> None:
    """Run a simple read-eval-print loop."""
    banner = r"""
  ███╗   ███╗██╗████████╗██████╗ ███████╗    ███╗   ███╗ █████╗ ██████╗
  ████╗ ████║██║╚══██╔══╝██╔══██╗██╔════╝    ████╗ ████║██╔══██╗██╔══██╗
  ██╔████╔██║██║   ██║   ██████╔╝█████╗      ██╔████╔██║███████║██████╔╝
  ██║╚██╔╝██║██║   ██║   ██╔══██╗██╔══╝      ██║╚██╔╝██║██╔══██║██╔═══╝
  ██║ ╚═╝ ██║██║   ██║   ██║  ██║███████╗    ██║ ╚═╝ ██║██║  ██║██║
  ╚═╝     ╚═╝╚═╝   ╚═╝   ╚═╝  ╚═╝╚══════╝    ╚═╝     ╚═╝╚═╝  ╚═╝╚═╝
                        MITRE ATT&CK Mapping Agent
    """
    print(banner)
    print("  Type an attack type to get the MITRE ATT&CK mapping.")
    print("  Type 'list' to see all known attack keywords.")
    print("  Type 'quit' or 'exit' to leave.\n")

    while True:
        try:
            user_input = input("  Attack > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n  Exiting. Stay safe!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "q"):
            print("  Exiting. Stay safe!")
            break

        if user_input.lower() == "list":
            print("\n  Known attack-type keywords:\n")
            for record in MITRE_DB:
                kw_str = ", ".join(record["keywords"][:4])
                ellipsis = " …" if len(record["keywords"]) > 4 else ""
                print(f"    [{record['id']}] {record['name']}")
                print(f"         keywords: {kw_str}{ellipsis}")
            print()
            continue

        results = lookup(user_input)
        print(format_results(results, user_input))
        print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MITRE ATT&CK Mapping Agent – maps attack types to techniques."
    )
    parser.add_argument(
        "--attack", "-a",
        type=str,
        default=None,
        help="Attack type string to map (e.g. 'sql injection', 'ransomware').",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Output results as JSON.",
    )
    args = parser.parse_args()

    if args.attack:
        results = lookup(args.attack)
        if args.json:
            print(json.dumps(results, indent=2))
        else:
            print(format_results(results, args.attack))
    else:
        interactive_mode()


if __name__ == "__main__":
    main()
