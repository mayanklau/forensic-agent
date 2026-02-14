"""
Forensic Analysis Agent — Production Orchestrator
Agentic SOC v3 | Agent #7: Forensic Analyst

Agent Architecture:
  ForensicAgent (Orchestrator)
  ├── EvidenceProcessor    → Ingest and normalize digital evidence
  ├── ArtifactAnalyzer     → SLM-powered artifact classification & relevance scoring
  ├── TimelineReconstructor→ Build incident timeline from evidence
  ├── AttributionEngine    → Attribute actions to actors/processes
  ├── AntiForensicsDetector→ Detect evidence tampering and anti-forensic techniques
  ├── IOCExtractor         → Extract indicators of compromise
  ├── BeadMemoryInterface  → Cross-agent attack chain correlation
  └── ForensicReportGen    → Generate structured forensic reports

Integration:
  - Input: Triggers from Investigation Agent (#4), Response Agent (#5)
  - Bead Memory: Reads attack chain context, writes forensic findings
  - Output: Reports to Compliance Agent (#8), evidence for legal proceedings
"""

import uuid
import time
import logging
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ForensicAgent")


# ============================================================================
# DATA MODELS
# ============================================================================

class EvidenceType(Enum):
    FILE_SYSTEM = "file_system"
    REGISTRY = "registry"
    MEMORY = "memory"
    NETWORK = "network"
    EVENT_LOG = "event_log"
    BROWSER = "browser"
    EMAIL = "email"
    PROCESS = "process"
    DISK = "disk"


class RelevanceLevel(Enum):
    CRITICAL = 0
    HIGH = 1
    MEDIUM = 2
    LOW = 3
    IRRELEVANT = 4


class TimelinePhase(Enum):
    PRE_COMPROMISE = 0
    INITIAL_ACCESS = 1
    EXECUTION = 2
    PERSISTENCE = 3
    PRIVILEGE_ESCALATION = 4
    DEFENSE_EVASION = 5
    LATERAL_MOVEMENT = 6
    COLLECTION = 7
    EXFILTRATION = 8
    POST_INCIDENT = 9


@dataclass
class DigitalEvidence:
    """A single piece of digital forensic evidence."""
    evidence_id: str = ""
    evidence_type: str = "unknown"
    source: str = ""
    timestamp: str = ""
    raw_data: str = ""
    hash_value: str = ""
    chain_of_custody: List[str] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.evidence_id:
            self.evidence_id = f"EVD-{uuid.uuid4().hex[:8].upper()}"
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()


@dataclass
class ForensicArtifact:
    """Analyzed forensic artifact with SLM predictions."""
    artifact_id: str = ""
    evidence_id: str = ""
    artifact_type: str = "unknown"
    artifact_confidence: float = 0.0
    relevance: str = "medium"
    relevance_confidence: float = 0.0
    timeline_phase: str = "pre_compromise"
    timeline_confidence: float = 0.0
    is_tampered: bool = False
    tamper_probability: float = 0.0
    anti_forensic_technique: str = ""
    ioc_types: List[str] = field(default_factory=list)
    attribution_embedding: List[float] = field(default_factory=list)
    extracted_iocs: Dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.artifact_id:
            self.artifact_id = f"ART-{uuid.uuid4().hex[:8].upper()}"


@dataclass
class TimelineEvent:
    """A single event in the reconstructed timeline."""
    event_id: str = ""
    timestamp: str = ""
    phase: str = "pre_compromise"
    description: str = ""
    evidence_ids: List[str] = field(default_factory=list)
    confidence: float = 0.0
    mitre_technique: str = ""
    actor: str = "Unknown"

    def __post_init__(self):
        if not self.event_id:
            self.event_id = f"TLE-{uuid.uuid4().hex[:8].upper()}"


@dataclass
class ForensicFinding:
    """Complete forensic analysis finding."""
    finding_id: str = ""
    case_id: str = ""
    artifacts: List[ForensicArtifact] = field(default_factory=list)
    timeline: List[TimelineEvent] = field(default_factory=list)
    iocs_extracted: Dict = field(default_factory=dict)
    anti_forensics_detected: List[Dict] = field(default_factory=list)
    attribution: Dict = field(default_factory=dict)
    severity: str = "medium"
    confidence: float = 0.0
    recommendations: List[str] = field(default_factory=list)
    bead_chain_id: str = ""
    timestamp: str = ""

    def __post_init__(self):
        if not self.finding_id:
            self.finding_id = f"FF-{uuid.uuid4().hex[:12].upper()}"
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()


@dataclass
class BeadMemoryEntry:
    """Bead Memory entry for cross-agent correlation."""
    bead_id: str = ""
    chain_id: str = ""
    agent_source: str = "forensic_analyst"
    event_type: str = "forensic_finding"
    timestamp: str = ""
    mitre_tactic: str = ""
    mitre_technique: str = ""
    severity: str = "medium"
    confidence: float = 0.0
    related_entities: List[str] = field(default_factory=list)
    context: Dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.bead_id:
            self.bead_id = f"BEAD-{uuid.uuid4().hex[:10].upper()}"
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()


# ============================================================================
# EVIDENCE PROCESSOR
# ============================================================================

class EvidenceProcessor:
    """Ingest and normalize digital evidence."""

    def __init__(self):
        self.evidence_store: Dict[str, DigitalEvidence] = {}

    def ingest(self, raw_data: str, evidence_type: str = "unknown",
               source: str = "", metadata: Dict = None) -> DigitalEvidence:
        evidence = DigitalEvidence(
            evidence_type=evidence_type,
            source=source,
            raw_data=raw_data,
            metadata=metadata or {},
            chain_of_custody=[f"Ingested by ForensicAgent at {datetime.now(timezone.utc).isoformat()}"],
        )
        self.evidence_store[evidence.evidence_id] = evidence
        logger.info(f"Evidence ingested: {evidence.evidence_id} type={evidence_type}")
        return evidence

    def get_evidence(self, evidence_id: str) -> Optional[DigitalEvidence]:
        return self.evidence_store.get(evidence_id)

    def get_all_evidence(self) -> List[DigitalEvidence]:
        return list(self.evidence_store.values())


# ============================================================================
# ARTIFACT ANALYZER
# ============================================================================

class ArtifactAnalyzer:
    """SLM-powered artifact classification and analysis."""

    ARTIFACT_NAMES = [
        "file_system", "registry", "memory_dump", "network_capture",
        "event_log", "browser_artifact", "email_artifact", "process_artifact",
        "service_artifact", "scheduled_task", "prefetch", "shimcache",
        "amcache", "usn_journal", "mft_entry", "shellbag",
    ]

    RELEVANCE_NAMES = ["critical", "high", "medium", "low", "irrelevant"]

    TIMELINE_NAMES = [
        "pre_compromise", "initial_access", "execution", "persistence",
        "privilege_escalation", "defense_evasion", "lateral_movement",
        "collection", "exfiltration", "post_incident",
    ]

    IOC_TYPE_NAMES = [
        "ipv4", "ipv6", "domain", "url", "email",
        "file_hash_md5", "file_hash_sha1", "file_hash_sha256",
        "file_path", "registry_key", "mutex", "user_agent",
        "process_name", "service_name",
    ]

    ANTI_FORENSIC_NAMES = [
        "timestomping", "log_clearing", "secure_deletion", "slack_space_hiding",
        "alternate_data_streams", "fileless_malware", "process_hollowing",
        "dll_side_loading", "registry_hiding", "event_log_tampering",
    ]

    def __init__(self, model=None, tokenizer=None):
        self.model = model
        self.tokenizer = tokenizer

    def analyze(self, evidence: DigitalEvidence) -> ForensicArtifact:
        """Analyze evidence using SLM or heuristics."""
        if self.model and self.tokenizer:
            return self._slm_analysis(evidence)
        return self._heuristic_analysis(evidence)

    def _slm_analysis(self, evidence: DigitalEvidence) -> ForensicArtifact:
        """Use trained ForensicSLM for analysis."""
        import torch

        input_ids = self.tokenizer.encode(evidence.raw_data, add_special_tokens=True, max_length=256)
        input_tensor = torch.tensor([input_ids], dtype=torch.long)
        attention_mask = torch.tensor([[1 if id_ != 0 else 0 for id_ in input_ids]], dtype=torch.long)

        predictions = self.model.predict_forensic(input_tensor, attention_mask)

        artifact_idx = predictions["artifact_type"][0].item()
        relevance_idx = predictions["relevance_level"][0].item()
        timeline_idx = predictions["timeline_phase"][0].item()
        is_tampered = predictions["is_tampered"][0].item()
        tamper_prob = predictions["tamper_probability"][0].item()
        ioc_flags = predictions["ioc_types"][0].tolist()

        ioc_types = [self.IOC_TYPE_NAMES[i] for i, v in enumerate(ioc_flags) if v == 1]

        return ForensicArtifact(
            evidence_id=evidence.evidence_id,
            artifact_type=self.ARTIFACT_NAMES[artifact_idx],
            artifact_confidence=predictions["artifact_confidence"][0].item(),
            relevance=self.RELEVANCE_NAMES[relevance_idx],
            relevance_confidence=predictions["relevance_confidence"][0].item(),
            timeline_phase=self.TIMELINE_NAMES[timeline_idx],
            timeline_confidence=predictions["timeline_confidence"][0].item(),
            is_tampered=bool(is_tampered),
            tamper_probability=tamper_prob,
            ioc_types=ioc_types,
            attribution_embedding=predictions["attribution_embedding"][0].tolist(),
        )

    def _heuristic_analysis(self, evidence: DigitalEvidence) -> ForensicArtifact:
        """Heuristic-based analysis when SLM is not available."""
        text = evidence.raw_data.lower()

        # Artifact type detection
        artifact_type = "file_system"
        for keyword, atype in [
            ("registry", "registry"), ("memory", "memory_dump"),
            ("network", "network_capture"), ("event", "event_log"),
            ("browser", "browser_artifact"), ("email", "email_artifact"),
            ("process", "process_artifact"), ("prefetch", "prefetch"),
            ("shimcache", "shimcache"), ("amcache", "amcache"),
            ("usn", "usn_journal"), ("$mft", "mft_entry"),
            ("shellbag", "shellbag"),
        ]:
            if keyword in text:
                artifact_type = atype
                break

        # Relevance
        suspicious_keywords = ["suspicious", "malicious", "tampered", "anomal",
                              "attack", "exploit", "c2", "beacon", "injection"]
        suspicious_count = sum(1 for kw in suspicious_keywords if kw in text)
        if suspicious_count >= 3:
            relevance, rel_conf = "critical", 0.85
        elif suspicious_count >= 2:
            relevance, rel_conf = "high", 0.75
        elif suspicious_count >= 1:
            relevance, rel_conf = "medium", 0.60
        else:
            relevance, rel_conf = "low", 0.70

        # Timeline
        timeline_phase = "pre_compromise"
        for kw, phase in [
            ("initial access", "initial_access"), ("execution", "execution"),
            ("persistence", "persistence"), ("privilege", "privilege_escalation"),
            ("evasion", "defense_evasion"), ("lateral", "lateral_movement"),
            ("collection", "collection"), ("exfiltrat", "exfiltration"),
        ]:
            if kw in text:
                timeline_phase = phase
                break

        # Anti-forensics
        is_tampered = "tamper" in text or "anti-forensic" in text or "timestomp" in text
        tamper_prob = 0.8 if is_tampered else 0.1

        # IOC types
        import re
        ioc_types = []
        if re.search(r'\b(?:\d{1,3}\.){3}\d{1,3}\b', text):
            ioc_types.append("ipv4")
        if re.search(r'\b[a-f0-9]{32}\b', text):
            ioc_types.append("file_hash_md5")
        if re.search(r'\b[a-f0-9]{64}\b', text):
            ioc_types.append("file_hash_sha256")
        if re.search(r'[a-z]:\\', text):
            ioc_types.append("file_path")
        if re.search(r'hk[lcru]', text):
            ioc_types.append("registry_key")

        return ForensicArtifact(
            evidence_id=evidence.evidence_id,
            artifact_type=artifact_type,
            artifact_confidence=0.65,
            relevance=relevance,
            relevance_confidence=rel_conf,
            timeline_phase=timeline_phase,
            timeline_confidence=0.55,
            is_tampered=is_tampered,
            tamper_probability=tamper_prob,
            ioc_types=ioc_types,
        )


# ============================================================================
# TIMELINE RECONSTRUCTOR
# ============================================================================

class TimelineReconstructor:
    """Build incident timeline from analyzed artifacts."""

    def reconstruct(self, artifacts: List[ForensicArtifact],
                    evidence_store: Dict[str, DigitalEvidence]) -> List[TimelineEvent]:
        """Build timeline from artifacts."""
        events = []
        for artifact in artifacts:
            evidence = evidence_store.get(artifact.evidence_id)
            timestamp = evidence.timestamp if evidence else datetime.now(timezone.utc).isoformat()

            event = TimelineEvent(
                timestamp=timestamp,
                phase=artifact.timeline_phase,
                description=self._describe_event(artifact, evidence),
                evidence_ids=[artifact.evidence_id],
                confidence=artifact.timeline_confidence,
            )
            events.append(event)

        events.sort(key=lambda e: e.timestamp)
        return events

    def _describe_event(self, artifact: ForensicArtifact,
                        evidence: Optional[DigitalEvidence]) -> str:
        desc = f"{artifact.artifact_type} artifact"
        if artifact.is_tampered:
            desc += f" [TAMPERED: anti-forensics detected, p={artifact.tamper_probability:.2f}]"
        desc += f" (relevance: {artifact.relevance}, confidence: {artifact.artifact_confidence:.2f})"
        if artifact.ioc_types:
            desc += f" IOCs: {', '.join(artifact.ioc_types)}"
        return desc


# ============================================================================
# ANTI-FORENSICS DETECTOR
# ============================================================================

class AntiForensicsDetector:
    """Detect evidence tampering and anti-forensic techniques."""

    def detect(self, artifacts: List[ForensicArtifact]) -> List[Dict]:
        """Identify anti-forensic indicators across all artifacts."""
        findings = []
        tampered = [a for a in artifacts if a.is_tampered]

        for artifact in tampered:
            findings.append({
                "artifact_id": artifact.artifact_id,
                "evidence_id": artifact.evidence_id,
                "technique": artifact.anti_forensic_technique or "unknown",
                "probability": artifact.tamper_probability,
                "artifact_type": artifact.artifact_type,
                "severity": "high" if artifact.tamper_probability > 0.7 else "medium",
            })

        # Check for timeline gaps (potential log clearing)
        phases_present = set(a.timeline_phase for a in artifacts if a.relevance != "irrelevant")
        expected_phases = {"initial_access", "execution", "persistence"}
        missing = expected_phases - phases_present
        if missing and len(artifacts) > 5:
            findings.append({
                "artifact_id": "TIMELINE_GAP",
                "evidence_id": "",
                "technique": "potential_log_clearing",
                "probability": 0.6,
                "artifact_type": "timeline",
                "severity": "medium",
                "details": f"Missing expected phases: {', '.join(missing)}",
            })

        return findings


# ============================================================================
# IOC EXTRACTOR
# ============================================================================

class IOCExtractor:
    """Extract and consolidate indicators of compromise."""

    def extract(self, artifacts: List[ForensicArtifact],
                evidence_store: Dict[str, DigitalEvidence]) -> Dict:
        """Extract all IOCs from analyzed artifacts."""
        import re

        all_iocs = {
            "ipv4": set(), "ipv6": set(), "domains": set(),
            "urls": set(), "hashes_md5": set(), "hashes_sha1": set(),
            "hashes_sha256": set(), "file_paths": set(),
            "registry_keys": set(), "processes": set(),
        }

        for artifact in artifacts:
            if artifact.relevance in ("irrelevant", "low"):
                continue

            evidence = evidence_store.get(artifact.evidence_id)
            if not evidence:
                continue

            text = evidence.raw_data
            # Extract IOCs from raw evidence text
            for ip in re.findall(r'\b(?:\d{1,3}\.){3}\d{1,3}\b', text):
                if not ip.startswith("10.") and not ip.startswith("192.168.") and not ip.startswith("127."):
                    all_iocs["ipv4"].add(ip)

            for h in re.findall(r'\b[a-fA-F0-9]{64}\b', text):
                all_iocs["hashes_sha256"].add(h.lower())
            for h in re.findall(r'\b[a-fA-F0-9]{40}\b', text):
                all_iocs["hashes_sha1"].add(h.lower())
            for h in re.findall(r'\b[a-fA-F0-9]{32}\b', text):
                all_iocs["hashes_md5"].add(h.lower())

            for domain in re.findall(r'\b(?:[a-z0-9-]+\.)+(?:com|org|net|io|xyz|tk|ml)\b', text.lower()):
                if domain not in ("google.com", "microsoft.com", "office.net"):
                    all_iocs["domains"].add(domain)

        return {k: list(v) for k, v in all_iocs.items() if v}


# ============================================================================
# BEAD MEMORY INTERFACE
# ============================================================================

class BeadMemoryInterface:
    """Interface to Bead Memory for cross-agent correlation."""

    def __init__(self):
        self.beads: List[BeadMemoryEntry] = []
        self.chain_context: Dict[str, List[BeadMemoryEntry]] = {}

    def create_bead(self, finding: ForensicFinding,
                    chain_id: str = "") -> BeadMemoryEntry:
        """Create a bead from forensic finding."""
        bead = BeadMemoryEntry(
            chain_id=chain_id or finding.bead_chain_id,
            mitre_tactic="forensic_analysis",
            severity=finding.severity,
            confidence=finding.confidence,
            related_entities=[a.evidence_id for a in finding.artifacts[:10]],
            context={
                "finding_id": finding.finding_id,
                "case_id": finding.case_id,
                "artifact_count": len(finding.artifacts),
                "anti_forensics_count": len(finding.anti_forensics_detected),
                "timeline_phases": list(set(e.phase for e in finding.timeline)),
                "ioc_count": sum(len(v) for v in finding.iocs_extracted.values()),
            },
        )
        self.beads.append(bead)

        if bead.chain_id not in self.chain_context:
            self.chain_context[bead.chain_id] = []
        self.chain_context[bead.chain_id].append(bead)

        logger.info(f"Bead created: {bead.bead_id} chain={bead.chain_id}")
        return bead

    def query_chain(self, chain_id: str) -> List[BeadMemoryEntry]:
        """Get all beads in a chain."""
        return self.chain_context.get(chain_id, [])

    def query_by_entity(self, entity: str) -> List[BeadMemoryEntry]:
        """Find beads referencing an entity."""
        return [b for b in self.beads if entity in b.related_entities]


# ============================================================================
# FORENSIC REPORT GENERATOR
# ============================================================================

class ForensicReportGenerator:
    """Generate structured forensic reports."""

    def generate(self, finding: ForensicFinding) -> Dict:
        """Generate comprehensive forensic report."""
        report = {
            "report_id": f"FR-{uuid.uuid4().hex[:8].upper()}",
            "finding_id": finding.finding_id,
            "case_id": finding.case_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "executive_summary": self._executive_summary(finding),
            "severity": finding.severity,
            "confidence": finding.confidence,
            "evidence_summary": {
                "total_artifacts": len(finding.artifacts),
                "critical_artifacts": len([a for a in finding.artifacts if a.relevance == "critical"]),
                "tampered_artifacts": len([a for a in finding.artifacts if a.is_tampered]),
            },
            "timeline": [
                {
                    "event_id": e.event_id,
                    "timestamp": e.timestamp,
                    "phase": e.phase,
                    "description": e.description,
                    "confidence": e.confidence,
                }
                for e in finding.timeline
            ],
            "indicators_of_compromise": finding.iocs_extracted,
            "anti_forensics": finding.anti_forensics_detected,
            "attribution": finding.attribution,
            "recommendations": finding.recommendations,
            "chain_of_custody": self._chain_of_custody(finding),
        }
        return report

    def _executive_summary(self, finding: ForensicFinding) -> str:
        n_artifacts = len(finding.artifacts)
        n_critical = len([a for a in finding.artifacts if a.relevance == "critical"])
        n_tampered = len([a for a in finding.artifacts if a.is_tampered])
        n_iocs = sum(len(v) for v in finding.iocs_extracted.values())
        phases = sorted(set(e.phase for e in finding.timeline))

        summary = (
            f"Forensic analysis of case {finding.case_id} examined {n_artifacts} digital artifacts. "
            f"{n_critical} artifacts rated critical relevance. "
        )
        if n_tampered > 0:
            summary += f"WARNING: {n_tampered} artifacts show signs of tampering/anti-forensic activity. "
        if n_iocs > 0:
            summary += f"Extracted {n_iocs} indicators of compromise. "
        if phases:
            summary += f"Attack timeline spans phases: {', '.join(phases)}. "
        summary += f"Overall severity: {finding.severity.upper()}. Confidence: {finding.confidence:.0%}."
        return summary

    def _chain_of_custody(self, finding: ForensicFinding) -> List[Dict]:
        return [
            {"action": "Forensic analysis initiated", "timestamp": finding.timestamp, "agent": "ForensicAgent-v3"},
            {"action": f"Processed {len(finding.artifacts)} artifacts", "timestamp": finding.timestamp, "agent": "ForensicAgent-v3"},
            {"action": "Report generated", "timestamp": datetime.now(timezone.utc).isoformat(), "agent": "ForensicAgent-v3"},
        ]


# ============================================================================
# FORENSIC AGENT — MAIN ORCHESTRATOR
# ============================================================================

class ForensicAgent:
    """
    Production Forensic Analysis Agent for Agentic SOC v3.
    
    Agent #7: Processes digital evidence, classifies artifacts,
    reconstructs timelines, detects anti-forensics, extracts IOCs,
    and integrates with Bead Memory for cross-agent correlation.
    """

    def __init__(self, model=None, tokenizer=None):
        self.model = model
        self.tokenizer = tokenizer

        # Sub-components
        self.evidence_processor = EvidenceProcessor()
        self.artifact_analyzer = ArtifactAnalyzer(model, tokenizer)
        self.timeline_reconstructor = TimelineReconstructor()
        self.anti_forensics_detector = AntiForensicsDetector()
        self.ioc_extractor = IOCExtractor()
        self.bead_memory = BeadMemoryInterface()
        self.report_generator = ForensicReportGenerator()

        # State
        self.findings: Dict[str, ForensicFinding] = {}
        self.analysis_count = 0

        logger.info("ForensicAgent initialized (model=%s)", "loaded" if model else "heuristic")

    async def execute_analysis(self, evidence_items: List[Dict],
                                case_id: str = "",
                                bead_chain_id: str = "") -> ForensicFinding:
        """
        Main entry point for forensic analysis.
        
        Args:
            evidence_items: List of dicts with 'text', 'type', 'source' keys
            case_id: Case identifier for tracking
            bead_chain_id: Bead Memory chain for correlation
        
        Returns:
            ForensicFinding with complete analysis results
        """
        if not case_id:
            case_id = f"CASE-{uuid.uuid4().hex[:8].upper()}"

        logger.info(f"Starting forensic analysis: case={case_id}, evidence={len(evidence_items)}")

        # Step 1: Ingest evidence
        evidences = []
        for item in evidence_items:
            ev = self.evidence_processor.ingest(
                raw_data=item.get("text", ""),
                evidence_type=item.get("type", "unknown"),
                source=item.get("source", ""),
                metadata=item.get("metadata", {}),
            )
            evidences.append(ev)

        # Step 2: Query Bead Memory for chain context
        chain_context = []
        if bead_chain_id:
            chain_context = self.bead_memory.query_chain(bead_chain_id)
            if chain_context:
                logger.info(f"Found {len(chain_context)} beads in chain {bead_chain_id}")

        # Step 3: Analyze each piece of evidence
        artifacts = []
        for evidence in evidences:
            artifact = self.artifact_analyzer.analyze(evidence)
            artifacts.append(artifact)

        # Step 4: Reconstruct timeline
        timeline = self.timeline_reconstructor.reconstruct(
            artifacts, self.evidence_processor.evidence_store
        )

        # Step 5: Detect anti-forensics
        anti_forensics = self.anti_forensics_detector.detect(artifacts)

        # Step 6: Extract IOCs
        iocs = self.ioc_extractor.extract(
            artifacts, self.evidence_processor.evidence_store
        )

        # Step 7: Compute severity and confidence
        severity, confidence = self._compute_severity(artifacts, anti_forensics, iocs)

        # Step 8: Generate recommendations
        recommendations = self._generate_recommendations(
            artifacts, anti_forensics, iocs, timeline
        )

        # Step 9: Attribution
        attribution = self._compute_attribution(artifacts, chain_context)

        # Step 10: Build finding
        finding = ForensicFinding(
            case_id=case_id,
            artifacts=artifacts,
            timeline=timeline,
            iocs_extracted=iocs,
            anti_forensics_detected=anti_forensics,
            attribution=attribution,
            severity=severity,
            confidence=confidence,
            recommendations=recommendations,
            bead_chain_id=bead_chain_id,
        )

        # Step 11: Write to Bead Memory
        if bead_chain_id:
            self.bead_memory.create_bead(finding, bead_chain_id)

        # Store finding
        self.findings[finding.finding_id] = finding
        self.analysis_count += 1

        logger.info(
            f"Forensic analysis complete: finding={finding.finding_id} "
            f"severity={severity} artifacts={len(artifacts)} iocs={sum(len(v) for v in iocs.values())}"
        )

        return finding

    def _compute_severity(self, artifacts, anti_forensics, iocs) -> Tuple[str, float]:
        """Compute overall severity and confidence."""
        critical = len([a for a in artifacts if a.relevance == "critical"])
        high = len([a for a in artifacts if a.relevance == "high"])
        tampered = len(anti_forensics)
        ioc_count = sum(len(v) for v in iocs.values())

        score = (critical * 0.3 + high * 0.15 + tampered * 0.25 + min(ioc_count, 10) * 0.03)
        score = min(score, 1.0)

        if score > 0.7:
            severity = "critical"
        elif score > 0.5:
            severity = "high"
        elif score > 0.3:
            severity = "medium"
        else:
            severity = "low"

        confidence = min(0.95, 0.4 + len(artifacts) * 0.02 + (0.1 if self.model else 0))
        return severity, round(confidence, 2)

    def _generate_recommendations(self, artifacts, anti_forensics, iocs, timeline) -> List[str]:
        recs = []
        if any(a.relevance == "critical" for a in artifacts):
            recs.append("IMMEDIATE: Isolate affected systems. Preserve volatile evidence before shutdown.")
        if anti_forensics:
            recs.append("WARNING: Anti-forensic activity detected. Verify evidence integrity. Consider alternate data sources.")
        if iocs.get("ipv4") or iocs.get("domains"):
            recs.append("BLOCK: Add extracted network IOCs to firewall/proxy blocklists.")
        if iocs.get("hashes_sha256") or iocs.get("hashes_md5"):
            recs.append("DETECT: Add file hash IOCs to EDR detection rules.")
        if any(e.phase == "lateral_movement" for e in timeline):
            recs.append("CONTAIN: Lateral movement detected. Audit adjacent systems for compromise indicators.")
        if any(e.phase == "exfiltration" for e in timeline):
            recs.append("ALERT: Data exfiltration phase identified. Assess data loss scope and notify stakeholders.")
        if not recs:
            recs.append("MONITOR: Continue monitoring. No critical findings at this time.")
        return recs

    def _compute_attribution(self, artifacts, chain_context) -> Dict:
        """Basic attribution from chain context and artifact patterns."""
        attribution = {"actor": "Unknown", "confidence": 0.2, "method": "heuristic"}
        if chain_context:
            for bead in chain_context:
                if bead.context.get("attribution"):
                    attribution = bead.context["attribution"]
                    break
        return attribution

    def get_forensic_report(self, finding_id: str) -> Optional[Dict]:
        """Get formatted forensic report."""
        finding = self.findings.get(finding_id)
        if not finding:
            return None
        return self.report_generator.generate(finding)

    def get_agent_status(self) -> Dict:
        return {
            "agent": "ForensicAgent-v3",
            "agent_number": 7,
            "status": "operational",
            "model_loaded": self.model is not None,
            "total_analyses": self.analysis_count,
            "active_findings": len(self.findings),
            "evidence_count": len(self.evidence_processor.evidence_store),
            "bead_count": len(self.bead_memory.beads),
        }


# ============================================================================
# DEMO
# ============================================================================

if __name__ == "__main__":
    import asyncio

    async def demo():
        agent = ForensicAgent()

        evidence = [
            {
                "text": "[EVIDENCE] File system artifact: C:\\Windows\\Temp\\svc_update.exe SHA256:a1b2c3d4... Size: 245760 bytes. Created: 2025-11-15T10:30:00Z. SUSPICIOUS: Unsigned binary in temp directory mimicking system process.",
                "type": "file_system",
                "source": "disk_image_001",
            },
            {
                "text": "[EVIDENCE] Registry forensic artifact: Key=HKLM\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Run Value=C:\\Windows\\Temp\\svc_update.exe. SUSPICIOUS: Persistence mechanism.",
                "type": "registry",
                "source": "registry_hive",
            },
            {
                "text": "[TAMPERED] Anti-forensic evidence: Technique=timestomping. $STANDARD_INFORMATION created: 2020-01-01 does not match $FILE_NAME created: 2025-11-15.",
                "type": "file_system",
                "source": "mft_analysis",
            },
            {
                "text": "[EVIDENCE] Network forensic capture: TCP 192.168.1.50:49152 -> 45.33.32.156:443. Domain: c2-update.xyz. Beaconing pattern detected.",
                "type": "network",
                "source": "pcap_001",
            },
        ]

        finding = await agent.execute_analysis(
            evidence_items=evidence,
            case_id="CASE-DEMO-001",
            bead_chain_id="chain-demo-001",
        )

        report = agent.get_forensic_report(finding.finding_id)
        print(f"\n{'='*60}")
        print(f"  FORENSIC REPORT: {report['report_id']}")
        print(f"{'='*60}")
        print(f"Severity: {report['severity'].upper()}")
        print(f"Confidence: {report['confidence']:.0%}")
        print(f"\nSummary: {report['executive_summary']}")
        print(f"\nTimeline ({len(report['timeline'])} events):")
        for e in report['timeline']:
            print(f"  [{e['phase']}] {e['description'][:80]}...")
        print(f"\nIOCs: {report['indicators_of_compromise']}")
        print(f"Anti-forensics: {len(report['anti_forensics'])} findings")
        print(f"\nRecommendations:")
        for r in report['recommendations']:
            print(f"  - {r}")
        print(f"\nAgent Status: {agent.get_agent_status()}")

    asyncio.run(demo())
