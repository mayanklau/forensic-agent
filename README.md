# ForensicSLM v3 — Digital Forensic Analysis Agent

**Agentic SOC v3 | Agent #7: Forensic Analyst**

Custom 48.4M parameter Small Language Model with 6 multi-task heads for automated digital forensic analysis.

## Architecture

```
ForensicAgent (Orchestrator)
├── EvidenceProcessor        → Ingest & normalize digital evidence
├── ArtifactAnalyzer         → SLM-powered artifact classification
├── TimelineReconstructor    → Build incident timeline from evidence
├── AttributionEngine        → Contrastive embeddings for actor attribution
├── AntiForensicsDetector    → Detect evidence tampering techniques
├── IOCExtractor             → Extract indicators of compromise
├── BeadMemoryInterface      → Cross-agent attack chain correlation
└── ForensicReportGenerator  → Structured forensic reports
```

## 6 Multi-Task Heads

1. **Artifact Classification** — 16 forensic artifact types
2. **Evidence Relevance** — 5 levels (Critical → Irrelevant)
3. **Timeline Phase** — 10 kill-chain phases
4. **Attribution Scoring** — 128-dim contrastive embeddings (InfoNCE)
5. **Anti-Forensics Detection** — Binary (tampered vs clean)
6. **IOC Extraction** — 14 multi-label IOC types

## Test Results (CPU Validation)

| Task | F1 | Accuracy |
|------|-----|----------|
| Artifact Classification | 0.5274 | 83.2% |
| Evidence Relevance | 1.0000 | 100% |
| Timeline Phase | 0.7204 | 80.8% |
| Attribution AUC-ROC | 0.9678 | — |
| Anti-Forensics | 1.0000 | 100% |
| IOC Extraction | 0.5619 | — |

75/75 tests passing | 2.37M params (CPU) → 48.4M (Production)

## Quick Start

```python
from agent.forensic_agent import ForensicAgent
import asyncio

agent = ForensicAgent()
evidence = [
    {"text": "[EVIDENCE] File at C:\\Temp\\payload.exe ...", "type": "file_system"},
    {"text": "[TAMPERED] Timestomping detected", "type": "file_system"},
]
finding = asyncio.run(agent.execute_analysis(evidence, case_id="CASE-001"))
report = agent.get_forensic_report(finding.finding_id)
```
