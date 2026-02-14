"""
Forensic Training Data Generator
Agentic SOC v3 | Agent #7: Forensic Analyst

Generates synthetic forensic training data including:
  - File system artifacts (MFT entries, USN journal, Prefetch, etc.)
  - Registry forensic artifacts
  - Memory forensic artifacts (process injection, rootkits)
  - Network forensic captures
  - Event log entries (Windows Security, Sysmon, etc.)
  - Browser forensic artifacts
  - Anti-forensic evidence (timestomping, log clearing, etc.)
  - Timeline correlation events
  - Evidence chain-of-custody records
"""

import random
import hashlib
import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from pathlib import Path


class ForensicDataGenerator:
    """Generate synthetic digital forensic training data."""

    # MITRE ATT&CK mapping to timeline phases
    TIMELINE_MAP = {
        "initial_access": 1, "execution": 2, "persistence": 3,
        "privilege_escalation": 4, "defense_evasion": 5,
        "lateral_movement": 6, "collection": 7, "exfiltration": 8,
    }

    # Artifact types
    ARTIFACT_TYPES = [
        "file_system", "registry", "memory_dump", "network_capture",
        "event_log", "browser_artifact", "email_artifact", "process_artifact",
        "service_artifact", "scheduled_task", "prefetch", "shimcache",
        "amcache", "usn_journal", "mft_entry", "shellbag",
    ]

    MALICIOUS_PROCESSES = [
        "mimikatz.exe", "psexec.exe", "cobalt_strike_beacon.dll", "nc.exe",
        "procdump.exe", "rubeus.exe", "sharphound.exe", "bloodhound.exe",
        "lazagne.exe", "seatbelt.exe", "certutil.exe", "regsvr32.exe",
        "mshta.exe", "wmic.exe", "powershell.exe", "cmd.exe",
    ]

    BENIGN_PROCESSES = [
        "svchost.exe", "explorer.exe", "chrome.exe", "firefox.exe",
        "outlook.exe", "notepad.exe", "calc.exe", "mspaint.exe",
        "winlogon.exe", "csrss.exe", "lsass.exe", "services.exe",
        "taskhostw.exe", "conhost.exe", "dwm.exe", "RuntimeBroker.exe",
    ]

    REGISTRY_PERSISTENCE_KEYS = [
        r"HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\Run",
        r"HKCU\SOFTWARE\Microsoft\Windows\CurrentVersion\Run",
        r"HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\RunOnce",
        r"HKLM\SYSTEM\CurrentControlSet\Services",
        r"HKCU\SOFTWARE\Microsoft\Windows\CurrentVersion\Explorer\Shell Folders",
        r"HKLM\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon",
        r"HKLM\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Image File Execution Options",
        r"HKCU\SOFTWARE\Microsoft\Windows\CurrentVersion\Explorer\UserAssist",
    ]

    ANTI_FORENSIC_TECHNIQUES = [
        "timestomping", "log_clearing", "secure_deletion", "slack_space_hiding",
        "alternate_data_streams", "fileless_malware", "process_hollowing",
        "dll_side_loading", "registry_hiding", "event_log_tampering",
        "usn_journal_deletion", "prefetch_deletion", "browser_history_wiping",
        "disk_wiping", "encryption_of_artifacts",
    ]

    WINDOWS_EVENTS_SUSPICIOUS = [
        (4624, "Successful Logon"), (4625, "Failed Logon"),
        (4648, "Explicit Credential Logon"), (4672, "Special Privileges Assigned"),
        (4688, "Process Creation"), (4697, "Service Installed"),
        (4698, "Scheduled Task Created"), (4720, "User Account Created"),
        (4732, "Member Added to Security Group"),
        (1, "Sysmon Process Create"), (3, "Sysmon Network Connection"),
        (7, "Sysmon Image Loaded"), (8, "Sysmon CreateRemoteThread"),
        (10, "Sysmon ProcessAccess"), (11, "Sysmon FileCreate"),
        (12, "Sysmon RegistryEvent"), (13, "Sysmon RegistryValueSet"),
    ]

    THREAT_ACTORS = [
        "APT28", "APT29", "Lazarus", "Turla", "FIN7",
        "Carbanak", "Equation", "Sandworm", "Kimsuky", "Unknown",
    ]

    def __init__(self, seed: int = 42):
        random.seed(seed)
        self.base_time = datetime(2025, 11, 15, 8, 0, 0)

    def _random_hash(self, algo="sha256") -> str:
        data = random.randbytes(32)
        if algo == "md5":
            return hashlib.md5(data).hexdigest()
        elif algo == "sha1":
            return hashlib.sha1(data).hexdigest()
        return hashlib.sha256(data).hexdigest()

    def _random_ip(self) -> str:
        return f"{random.randint(1,223)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}"

    def _random_timestamp(self, hours_offset_range=(-72, 72)) -> str:
        offset = timedelta(hours=random.uniform(*hours_offset_range),
                          minutes=random.randint(0, 59),
                          seconds=random.randint(0, 59))
        ts = self.base_time + offset
        return ts.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    def _random_mac(self) -> str:
        return ":".join(f"{random.randint(0, 255):02x}" for _ in range(6))

    def _random_winpath(self, malicious=False) -> str:
        if malicious:
            dirs = ["C:\\Windows\\Temp", "C:\\Users\\Public\\Downloads",
                    "C:\\ProgramData", "C:\\Windows\\System32\\Tasks",
                    "C:\\Users\\admin\\AppData\\Local\\Temp"]
            names = ["svc_update.exe", "win32dll.dll", "taskhost.exe",
                     "dllhost.exe", "conhost.exe", "update.bat"]
        else:
            dirs = ["C:\\Windows\\System32", "C:\\Program Files",
                    "C:\\Program Files (x86)", "C:\\Windows"]
            names = ["notepad.exe", "calc.exe", "mspaint.exe", "explorer.exe"]
        return os.path.join(random.choice(dirs), random.choice(names))

    # ======================================================================
    # DATA GENERATORS
    # ======================================================================

    def generate_file_system_artifact(self, malicious=True) -> Dict:
        is_tampered = malicious and random.random() < 0.3
        proc = random.choice(self.MALICIOUS_PROCESSES if malicious else self.BENIGN_PROCESSES)
        fpath = self._random_winpath(malicious)
        ts_created = self._random_timestamp()
        ts_modified = self._random_timestamp((-24, 0))
        fhash = self._random_hash("sha256")
        fsize = random.randint(1024, 10485760)

        artifact_type = random.choice(["mft_entry", "usn_journal", "prefetch", "file_system"])
        artifact_label = self.ARTIFACT_TYPES.index(artifact_type)
        timeline_phase = random.choice([2, 3, 5]) if malicious else 0

        anti_forensics = ""
        if is_tampered:
            technique = random.choice(["timestomping", "alternate_data_streams", "slack_space_hiding"])
            anti_forensics = f" Anti-forensic indicators: {technique} detected."
            if technique == "timestomping":
                anti_forensics += f" $STANDARD_INFORMATION timestamp does not match $FILE_NAME timestamp."

        text = (
            f"[EVIDENCE] File system artifact analysis: {artifact_type.upper()} entry for {fpath}. "
            f"SHA256: {fhash}. File size: {fsize} bytes. "
            f"Created: {ts_created}. Modified: {ts_modified}. "
            f"Process: {proc}. "
            f"{'SUSPICIOUS: File located in temp directory with system process name.' if malicious else 'Standard system file in expected location.'}"
            f"{anti_forensics}"
        )

        ioc_labels = [0]*14
        ioc_labels[7] = 1  # file_hash_sha256
        ioc_labels[8] = 1  # file_path
        if malicious:
            ioc_labels[12] = 1  # process_name

        return {
            "text": text,
            "artifact_label": artifact_label,
            "relevance_label": 0 if malicious else 3,
            "timeline_label": timeline_phase,
            "attribution_label": random.randint(0, 9) if malicious else 9,
            "anti_forensics_label": 1 if is_tampered else 0,
            "ioc_labels": ioc_labels,
            "is_malicious": malicious,
            "category": "file_system",
        }

    def generate_registry_artifact(self, malicious=True) -> Dict:
        key = random.choice(self.REGISTRY_PERSISTENCE_KEYS)
        value = self._random_winpath(malicious)
        ts = self._random_timestamp()
        is_tampered = malicious and random.random() < 0.2

        text = (
            f"[EVIDENCE] Registry forensic artifact: Key={key} Value={value}. "
            f"Last modified: {ts}. "
            f"{'SUSPICIOUS: Known persistence mechanism detected. Value points to unsigned binary in temp location.' if malicious else 'Standard registry entry for legitimate application.'}"
            f"{' Anti-forensic indicators: registry_hiding via alternate key path.' if is_tampered else ''}"
        )

        ioc_labels = [0]*14
        ioc_labels[8] = 1  # file_path
        ioc_labels[9] = 1  # registry_key

        return {
            "text": text,
            "artifact_label": 1,  # registry
            "relevance_label": 0 if malicious else 3,
            "timeline_label": 3 if malicious else 0,
            "attribution_label": random.randint(0, 9) if malicious else 9,
            "anti_forensics_label": 1 if is_tampered else 0,
            "ioc_labels": ioc_labels,
            "is_malicious": malicious,
            "category": "registry",
        }

    def generate_memory_artifact(self, malicious=True) -> Dict:
        pid = random.randint(100, 65535)
        proc = random.choice(self.MALICIOUS_PROCESSES if malicious else self.BENIGN_PROCESSES)
        addr = f"0x{random.randint(0x10000000, 0x7FFFFFFF):08X}"
        parent = random.choice(self.BENIGN_PROCESSES)
        is_tampered = malicious and random.random() < 0.25

        techniques = []
        if malicious:
            techniques = random.sample(["process_injection", "dll_hollowing", "api_hooking",
                                        "reflective_dll_load", "token_manipulation"], k=random.randint(1, 2))

        text = (
            f"[EVIDENCE] Memory forensic analysis: PID:{pid} Process={proc} "
            f"Parent={parent} BaseAddress={addr}. "
            f"{'SUSPICIOUS: ' + ', '.join(techniques) + ' detected in process memory.' if malicious else 'Normal process memory layout, no anomalies detected.'}"
            f"{'VAD analysis shows executable memory region with no backing file.' if malicious and 'process_injection' in techniques else ''}"
            f"{' Anti-forensic: process_hollowing replaced legitimate image.' if is_tampered else ''}"
        )

        ioc_labels = [0]*14
        ioc_labels[12] = 1  # process_name
        if malicious:
            ioc_labels[8] = 1  # file_path

        return {
            "text": text,
            "artifact_label": 2,  # memory_dump
            "relevance_label": 0 if malicious else 4,
            "timeline_label": random.choice([2, 4]) if malicious else 0,
            "attribution_label": random.randint(0, 9) if malicious else 9,
            "anti_forensics_label": 1 if is_tampered else 0,
            "ioc_labels": ioc_labels,
            "is_malicious": malicious,
            "category": "memory",
        }

    def generate_network_artifact(self, malicious=True) -> Dict:
        src_ip = self._random_ip()
        dst_ip = self._random_ip()
        src_port = random.randint(1024, 65535)
        dst_port = random.choice([80, 443, 8080, 4444, 8443, 53, 22, 3389] if malicious else [80, 443, 53, 22])
        proto = random.choice(["TCP", "UDP", "HTTP", "HTTPS", "DNS"])
        mac = self._random_mac()
        ts = self._random_timestamp()
        bytes_tx = random.randint(64, 1048576)
        domain = f"{'c2-' if malicious else 'www.'}{random.choice(['update','cdn','api','service'])}.{random.choice(['com','net','io','xyz'])}"

        text = (
            f"[EVIDENCE] Network forensic capture: {proto} {src_ip}:{src_port} -> {dst_ip}:{dst_port}. "
            f"MAC: {mac}. Timestamp: {ts}. Bytes: {bytes_tx}. "
            f"Domain: {domain}. "
            f"{'SUSPICIOUS: Connection to known C2 infrastructure. Beaconing pattern detected with regular interval.' if malicious else 'Standard web browsing traffic to legitimate domain.'}"
        )

        ioc_labels = [0]*14
        ioc_labels[0] = 1  # ipv4
        ioc_labels[2] = 1  # domain
        if malicious:
            ioc_labels[3] = 1  # url

        return {
            "text": text,
            "artifact_label": 3,  # network_capture
            "relevance_label": 1 if malicious else 4,
            "timeline_label": random.choice([1, 6, 8]) if malicious else 0,
            "attribution_label": random.randint(0, 9) if malicious else 9,
            "anti_forensics_label": 0,
            "ioc_labels": ioc_labels,
            "is_malicious": malicious,
            "category": "network",
        }

    def generate_event_log_artifact(self, malicious=True) -> Dict:
        event_id, event_desc = random.choice(self.WINDOWS_EVENTS_SUSPICIOUS)
        ts = self._random_timestamp()
        user = random.choice(["SYSTEM", "admin", "svc_account", "NT AUTHORITY\\SYSTEM",
                              "DOMAIN\\jsmith", "DOMAIN\\admin"])
        proc = random.choice(self.MALICIOUS_PROCESSES if malicious else self.BENIGN_PROCESSES)
        is_tampered = malicious and random.random() < 0.15

        text = (
            f"[EVIDENCE] Event log entry: EventID:{event_id} ({event_desc}). "
            f"Timestamp: {ts}. User: {user}. Process: {proc}. "
            f"Source: {'Security' if event_id >= 4000 else 'Sysmon'}. "
            f"{'SUSPICIOUS: Abnormal process creation under SYSTEM context with command-line encoding.' if malicious else 'Normal system event during standard operations.'}"
            f"{' Anti-forensic: Surrounding event logs show gap indicating log_clearing between timestamps.' if is_tampered else ''}"
        )

        ioc_labels = [0]*14
        ioc_labels[12] = 1  # process_name
        if malicious:
            ioc_labels[8] = 1  # file_path

        return {
            "text": text,
            "artifact_label": 4,  # event_log
            "relevance_label": 0 if malicious else 3,
            "timeline_label": random.choice([1, 2, 3, 4, 5]) if malicious else 0,
            "attribution_label": random.randint(0, 9) if malicious else 9,
            "anti_forensics_label": 1 if is_tampered else 0,
            "ioc_labels": ioc_labels,
            "is_malicious": malicious,
            "category": "event_log",
        }

    def generate_browser_artifact(self, malicious=True) -> Dict:
        ts = self._random_timestamp()
        if malicious:
            url = f"https://{''.join(random.choices('abcdefghijklmnop', k=8))}.{random.choice(['xyz','tk','ml'])}/{'payload' if random.random() < 0.5 else 'update'}.{'exe' if random.random() < 0.3 else 'html'}"
            title = random.choice(["Invoice_2025.pdf", "Security Update Required", "Document Shared With You", "Account Verification"])
        else:
            url = f"https://www.{random.choice(['google','stackoverflow','github','microsoft'])}.com/{random.choice(['search','questions','repos','docs'])}"
            title = random.choice(["Google Search", "Stack Overflow", "GitHub", "Microsoft Docs"])

        user_agent = f"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/{random.randint(90,120)}.0.{random.randint(1000,9999)}.{random.randint(10,99)}"

        text = (
            f"[EVIDENCE] Browser forensic artifact: URL={url}. "
            f"Title=\"{title}\". Timestamp: {ts}. "
            f"UserAgent: {user_agent}. "
            f"{'SUSPICIOUS: URL pattern matches known phishing infrastructure. Downloaded executable from untrusted domain.' if malicious else 'Standard browsing activity to legitimate site.'}"
        )

        ioc_labels = [0]*14
        ioc_labels[2] = 1  # domain
        ioc_labels[3] = 1  # url
        ioc_labels[11] = 1  # user_agent

        return {
            "text": text,
            "artifact_label": 5,  # browser_artifact
            "relevance_label": 1 if malicious else 4,
            "timeline_label": 1 if malicious else 0,
            "attribution_label": random.randint(0, 9) if malicious else 9,
            "anti_forensics_label": 0,
            "ioc_labels": ioc_labels,
            "is_malicious": malicious,
            "category": "browser",
        }

    def generate_anti_forensic_sample(self) -> Dict:
        technique = random.choice(self.ANTI_FORENSIC_TECHNIQUES)
        ts = self._random_timestamp()
        fpath = self._random_winpath(True)

        details = {
            "timestomping": f"$STANDARD_INFORMATION created: 2020-01-01 does not match $FILE_NAME created: {ts}. MAC timestamps inconsistent with USN journal entries.",
            "log_clearing": f"Event log gap detected: No events between {self._random_timestamp((-48,-24))} and {ts}. EventID:1102 (Log cleared) found. {random.randint(500,5000)} events missing.",
            "secure_deletion": f"File slack space analysis: {fpath} shows zeroed sectors where data remnants expected. SDelete pattern detected in MFT entry.",
            "alternate_data_streams": f"NTFS ADS detected: {fpath}:Zone.Identifier contains hidden executable payload. ADS size: {random.randint(1024, 51200)} bytes.",
            "fileless_malware": f"PowerShell scriptblock logging captured encoded payload in memory. No on-disk artifact. WMI event subscription persistence established.",
            "process_hollowing": f"Process {random.choice(self.BENIGN_PROCESSES)} at PID:{random.randint(1000,65535)} shows memory image mismatch with disk image. PE header relocated.",
            "event_log_tampering": f"Event log record count mismatch: Header reports {random.randint(1000,5000)} records, actual count {random.randint(500,999)}. Selective deletion detected.",
            "usn_journal_deletion": f"$UsnJrnl:$J deleted at {ts}. Journal ID changed. Previous entries irrecoverable. Indicates anti-forensic activity.",
            "prefetch_deletion": f"Prefetch directory C:\\Windows\\Prefetch shows {random.randint(0,5)} files, expected 100+. Timestamps indicate bulk deletion at {ts}.",
        }

        detail = details.get(technique, f"Anti-forensic technique '{technique}' detected at {ts}. Evidence integrity compromised.")

        text = f"[TAMPERED] Anti-forensic evidence: Technique={technique}. {detail}"

        ioc_labels = [0]*14
        ioc_labels[8] = 1  # file_path

        return {
            "text": text,
            "artifact_label": random.choice([0, 1, 2, 4, 13, 14]),
            "relevance_label": 0,
            "timeline_label": 5,  # defense_evasion
            "attribution_label": random.randint(0, 8),
            "anti_forensics_label": 1,
            "ioc_labels": ioc_labels,
            "is_malicious": True,
            "category": "anti_forensics",
        }

    def generate_timeline_event(self, malicious=True) -> Dict:
        """Generate a timeline correlation event."""
        phase = random.randint(0, 9)
        phase_name = list({
            0: "pre_compromise", 1: "initial_access", 2: "execution",
            3: "persistence", 4: "privilege_escalation", 5: "defense_evasion",
            6: "lateral_movement", 7: "collection", 8: "exfiltration",
            9: "post_incident",
        }.values())[phase]
        ts = self._random_timestamp()
        actor = random.choice(self.THREAT_ACTORS) if malicious else "N/A"

        phase_details = {
            0: f"Pre-compromise reconnaissance: DNS queries to target domain from external IP {self._random_ip()}.",
            1: f"Initial access: Spearphishing attachment opened. Process {random.choice(self.MALICIOUS_PROCESSES)} spawned from outlook.exe.",
            2: f"Execution: PowerShell -enc base64 payload executed. Child process created at {self._random_winpath(True)}.",
            3: f"Persistence: Registry run key created at {random.choice(self.REGISTRY_PERSISTENCE_KEYS)}. Scheduled task 'WindowsUpdate' created.",
            4: f"Privilege escalation: Token manipulation detected. Process elevated from medium to high integrity. SeDebugPrivilege enabled.",
            5: f"Defense evasion: AMSI bypass detected. Event logs cleared (EventID:1102). Prefetch files deleted.",
            6: f"Lateral movement: PsExec detected {self._random_ip()} -> {self._random_ip()}. Remote service installed on target host.",
            7: f"Collection: Staged data found in C:\\Windows\\Temp\\data.zip ({random.randint(10,500)}MB). Keylogger output in AppData.",
            8: f"Exfiltration: Large data transfer {random.randint(100,5000)}MB to {self._random_ip()}:{random.choice([443,8443,53])}. DNS tunneling indicators.",
            9: f"Post-incident: Cleanup scripts executed. Backdoor persistence maintained at {self._random_winpath(True)}.",
        }

        text = (
            f"[TIMELINE] Phase: {phase_name}. Timestamp: {ts}. "
            f"{'Attribution: ' + actor + '. ' if malicious else ''}"
            f"{phase_details.get(phase, 'Timeline event recorded.')}"
        )

        ioc_labels = [0]*14
        ioc_labels[0] = 1 if random.random() < 0.5 else 0
        ioc_labels[8] = 1
        ioc_labels[12] = 1 if malicious else 0

        return {
            "text": text,
            "artifact_label": random.choice(range(16)),
            "relevance_label": 0 if malicious else 2,
            "timeline_label": phase,
            "attribution_label": self.THREAT_ACTORS.index(actor) if malicious else 9,
            "anti_forensics_label": 1 if phase == 5 and malicious else 0,
            "ioc_labels": ioc_labels,
            "is_malicious": malicious,
            "category": "timeline",
        }

    def generate_benign_baseline(self) -> Dict:
        """Generate benign system activity for baseline comparison."""
        category = random.choice(["file_system", "registry", "event_log", "network", "process"])
        ts = self._random_timestamp()
        proc = random.choice(self.BENIGN_PROCESSES)

        templates = {
            "file_system": f"[EVIDENCE] Benign file activity: {proc} accessed C:\\Users\\jsmith\\Documents\\report.docx. Read operation. Size: {random.randint(1024, 102400)} bytes. Timestamp: {ts}.",
            "registry": f"[EVIDENCE] Standard registry access: {proc} queried HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Explorer. Read-only. Timestamp: {ts}.",
            "event_log": f"[EVIDENCE] Normal event: EventID:{random.choice([4624, 4634, 7036, 7040])} User: DOMAIN\\jsmith. Standard logon/service event. Timestamp: {ts}.",
            "network": f"[EVIDENCE] Normal network: {proc} connected to {random.choice(['www.google.com', 'update.microsoft.com', 'cdn.office.net'])}:443. HTTPS. Bytes: {random.randint(100, 50000)}. Timestamp: {ts}.",
            "process": f"[EVIDENCE] Normal process: {proc} PID:{random.randint(100,65535)} started by explorer.exe. Standard user context. Digital signature valid. Timestamp: {ts}.",
        }

        ioc_labels = [0]*14

        return {
            "text": templates[category],
            "artifact_label": {"file_system": 0, "registry": 1, "event_log": 4, "network": 3, "process": 7}[category],
            "relevance_label": 4,  # irrelevant
            "timeline_label": 0,   # pre_compromise (normal)
            "attribution_label": 9,  # Unknown/N/A
            "anti_forensics_label": 0,
            "ioc_labels": ioc_labels,
            "is_malicious": False,
            "category": "benign",
        }

    # ======================================================================
    # DATASET GENERATION
    # ======================================================================

    def generate_dataset(self) -> List[Dict]:
        """Generate complete forensic training dataset."""
        dataset = []

        generators = [
            ("file system (malicious)", lambda: self.generate_file_system_artifact(True), 1200),
            ("file system (benign)", lambda: self.generate_file_system_artifact(False), 600),
            ("registry (malicious)", lambda: self.generate_registry_artifact(True), 800),
            ("registry (benign)", lambda: self.generate_registry_artifact(False), 400),
            ("memory (malicious)", lambda: self.generate_memory_artifact(True), 800),
            ("memory (benign)", lambda: self.generate_memory_artifact(False), 400),
            ("network (malicious)", lambda: self.generate_network_artifact(True), 1000),
            ("network (benign)", lambda: self.generate_network_artifact(False), 500),
            ("event log (malicious)", lambda: self.generate_event_log_artifact(True), 1200),
            ("event log (benign)", lambda: self.generate_event_log_artifact(False), 600),
            ("browser (malicious)", lambda: self.generate_browser_artifact(True), 600),
            ("browser (benign)", lambda: self.generate_browser_artifact(False), 300),
            ("anti-forensics", self.generate_anti_forensic_sample, 1500),
            ("timeline (malicious)", lambda: self.generate_timeline_event(True), 1500),
            ("timeline (benign)", lambda: self.generate_timeline_event(False), 500),
            ("benign baselines", self.generate_benign_baseline, 2000),
        ]

        for name, gen_fn, count in generators:
            print(f"[ForensicDataGen] Generating {name}...")
            for _ in range(count):
                dataset.append(gen_fn())

        random.shuffle(dataset)

        malicious = sum(1 for d in dataset if d["is_malicious"])
        benign = len(dataset) - malicious

        print(f"[ForensicDataGen] Total samples: {len(dataset):,}")
        print(f"[ForensicDataGen] Malicious: {malicious:,}")
        print(f"[ForensicDataGen] Benign: {benign:,}")

        return dataset

    def save_dataset(self, dataset: List[Dict], output_dir: str):
        """Save dataset to disk."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        with open(os.path.join(output_dir, "forensic_dataset.json"), 'w') as f:
            json.dump(dataset, f, indent=2)
        print(f"[ForensicDataGen] Saved to {output_dir}/forensic_dataset.json")


if __name__ == "__main__":
    gen = ForensicDataGenerator(seed=42)
    dataset = gen.generate_dataset()
    gen.save_dataset(dataset, "data/generated")
