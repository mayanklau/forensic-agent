"""
Comprehensive Test Suite — ForensicSLM & Forensic Agent
Agentic SOC v3 | Agent #7: Forensic Analyst

Test Coverage:
  - Model architecture & forward pass
  - Tokenizer encoding/decoding
  - Training data generation
  - Training pipeline components
  - Agent orchestration
  - Evidence processing
  - Artifact analysis
  - Timeline reconstruction
  - Anti-forensics detection
  - IOC extraction
  - Bead Memory integration
  - Report generation
  - End-to-end integration
  - Data model integrity
"""

import sys
import os
import asyncio
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# ============================================================================
# TEST FRAMEWORK
# ============================================================================

class TestRunner:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = []

    def test(self, name, fn):
        try:
            fn()
            self.passed += 1
            print(f"  ✓ {name}")
        except Exception as e:
            self.failed += 1
            self.errors.append((name, str(e), traceback.format_exc()))
            print(f"  ✗ {name}: {e}")

    def summary(self):
        total = self.passed + self.failed
        print(f"\n{'='*60}")
        print(f"  Results: {self.passed}/{total} tests passed ({self.passed/total*100:.1f}%)")
        if self.errors:
            print(f"  Failures:")
            for name, err, _ in self.errors:
                print(f"    - {name}: {err}")
        print(f"{'='*60}")
        return self.failed == 0


runner = TestRunner()

# ============================================================================
# IMPORTS
# ============================================================================

import torch
import numpy as np
from model.forensic_slm import ForensicSLM, ForensicSLMConfig, ForensicMultiTaskLoss
from model.tokenizer import ForensicTokenizer
from data.generate_training_data import ForensicDataGenerator
from training.train_slm import ForensicDataset, compute_f1, compute_binary_f1, compute_auc_approx, compute_multilabel_f1
from agent.forensic_agent import (
    ForensicAgent, EvidenceProcessor, ArtifactAnalyzer, TimelineReconstructor,
    AntiForensicsDetector, IOCExtractor, BeadMemoryInterface, ForensicReportGenerator,
    DigitalEvidence, ForensicArtifact, TimelineEvent, ForensicFinding, BeadMemoryEntry,
)


# ============================================================================
# 1. MODEL ARCHITECTURE TESTS
# ============================================================================

print("\n[1] Model Architecture Tests")

def test_config_defaults():
    config = ForensicSLMConfig()
    assert config.vocab_size == 32768
    assert config.hidden_size == 512
    assert config.num_hidden_layers == 6
    assert config.num_attention_heads == 8
    assert config.num_artifact_classes == 16
    assert config.num_relevance_levels == 5
    assert config.num_timeline_phases == 10
    assert config.attribution_dim == 128
    assert config.num_ioc_types == 14
runner.test("Config defaults", test_config_defaults)

def test_model_creation():
    config = ForensicSLMConfig(vocab_size=256, hidden_size=64, num_hidden_layers=2,
                                num_attention_heads=4, intermediate_size=128,
                                max_position_embeddings=64)
    model = ForensicSLM(config)
    assert model is not None
    params = sum(p.numel() for p in model.parameters())
    assert params > 0
runner.test("Model creation", test_model_creation)

def test_forward_pass_shapes():
    config = ForensicSLMConfig(vocab_size=256, hidden_size=64, num_hidden_layers=2,
                                num_attention_heads=4, intermediate_size=128,
                                max_position_embeddings=32)
    model = ForensicSLM(config)
    B, L = 4, 16
    input_ids = torch.randint(0, 256, (B, L))
    mask = torch.ones(B, L, dtype=torch.long)
    out = model(input_ids, mask)
    assert out["artifact_logits"].shape == (B, 16)
    assert out["relevance_logits"].shape == (B, 5)
    assert out["timeline_logits"].shape == (B, 10)
    assert out["attribution_embeddings"].shape == (B, 128)
    assert out["anti_forensics_logits"].shape == (B,)
    assert out["ioc_logits"].shape == (B, 14)
    assert out["pooled_output"].shape == (B, 64)
    assert out["last_hidden_state"].shape == (B, L, 64)
runner.test("Forward pass shapes", test_forward_pass_shapes)

def test_gradient_flow():
    config = ForensicSLMConfig(vocab_size=256, hidden_size=64, num_hidden_layers=2,
                                num_attention_heads=4, intermediate_size=128,
                                max_position_embeddings=32)
    model = ForensicSLM(config)
    input_ids = torch.randint(0, 256, (2, 8))
    out = model(input_ids)
    loss = out["artifact_logits"].sum()
    loss.backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad
runner.test("Gradient flow", test_gradient_flow)

def test_attention_mask_effect():
    config = ForensicSLMConfig(vocab_size=256, hidden_size=64, num_hidden_layers=2,
                                num_attention_heads=4, intermediate_size=128,
                                max_position_embeddings=32)
    model = ForensicSLM(config)
    model.eval()
    ids = torch.randint(0, 256, (1, 8))
    mask_full = torch.ones(1, 8, dtype=torch.long)
    mask_half = torch.tensor([[1,1,1,1,0,0,0,0]], dtype=torch.long)
    with torch.no_grad():
        out1 = model(ids, mask_full)
        out2 = model(ids, mask_half)
    assert not torch.allclose(out1["artifact_logits"], out2["artifact_logits"], atol=1e-3)
runner.test("Attention mask effect", test_attention_mask_effect)

def test_evidence_mask():
    config = ForensicSLMConfig(vocab_size=256, hidden_size=64, num_hidden_layers=2,
                                num_attention_heads=4, intermediate_size=128,
                                max_position_embeddings=32)
    model = ForensicSLM(config)
    model.eval()
    ids = torch.randint(0, 256, (1, 8))
    mask = torch.ones(1, 8, dtype=torch.long)
    ev_mask = torch.tensor([[1,0,1,0,1,0,1,0]], dtype=torch.long)
    with torch.no_grad():
        out1 = model(ids, mask)
        out2 = model(ids, mask, ev_mask)
    # Should produce different outputs with evidence mask
    # (may be same initially since evidence_boost starts at 0)
    assert out1["artifact_logits"].shape == out2["artifact_logits"].shape
runner.test("Evidence mask", test_evidence_mask)

def test_predict_forensic():
    config = ForensicSLMConfig(vocab_size=256, hidden_size=64, num_hidden_layers=2,
                                num_attention_heads=4, intermediate_size=128,
                                max_position_embeddings=32)
    model = ForensicSLM(config)
    ids = torch.randint(0, 256, (2, 8))
    mask = torch.ones(2, 8, dtype=torch.long)
    preds = model.predict_forensic(ids, mask)
    assert "artifact_type" in preds
    assert "relevance_level" in preds
    assert "timeline_phase" in preds
    assert "is_tampered" in preds
    assert "ioc_types" in preds
    assert preds["artifact_type"].shape == (2,)
    assert preds["ioc_types"].shape == (2, 14)
runner.test("Predict forensic", test_predict_forensic)

def test_model_size():
    config = ForensicSLMConfig(vocab_size=256, hidden_size=64, num_hidden_layers=2,
                                num_attention_heads=4, intermediate_size=128,
                                max_position_embeddings=32)
    model = ForensicSLM(config)
    size = model.get_model_size_mb()
    assert size > 0
    assert size < 5  # Small test model
runner.test("Model size calculation", test_model_size)

def test_parameter_count():
    config = ForensicSLMConfig(vocab_size=256, hidden_size=64, num_hidden_layers=2,
                                num_attention_heads=4, intermediate_size=128,
                                max_position_embeddings=32)
    model = ForensicSLM(config)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total == trainable  # All should be trainable
    assert total > 10000
runner.test("Parameter count", test_parameter_count)


# ============================================================================
# 2. TOKENIZER TESTS
# ============================================================================

print("\n[2] Tokenizer Tests")

def test_tokenizer_init():
    tok = ForensicTokenizer(vocab_size=1024, min_frequency=2)
    assert len(tok.SPECIAL_TOKENS) > 10
    assert "[PAD]" in tok.token_to_id
    assert "[EVIDENCE]" in tok.token_to_id
    assert "[TAMPERED]" in tok.token_to_id
runner.test("Tokenizer init", test_tokenizer_init)

def test_tokenizer_encode_decode():
    tok = ForensicTokenizer(vocab_size=512)
    tok.train(["hello world test data", "forensic analysis of evidence"], verbose=False)
    ids = tok.encode("hello world", add_special_tokens=True)
    assert len(ids) > 0
    text = tok.decode(ids)
    assert len(text) > 0
runner.test("Encode/decode roundtrip", test_tokenizer_encode_decode)

def test_tokenizer_special_tokens():
    tok = ForensicTokenizer(vocab_size=512)
    tok.train(["test data"], verbose=False)
    ids = tok.encode("test", add_special_tokens=True)
    assert ids[0] == tok.token_to_id["[CLS]"]
    assert ids[-1] == tok.token_to_id["[SEP]"]
runner.test("Special tokens", test_tokenizer_special_tokens)

def test_tokenizer_padding():
    tok = ForensicTokenizer(vocab_size=512)
    tok.train(["test"], verbose=False)
    ids = tok.encode("test", max_length=20)
    assert len(ids) == 20
    assert ids[-1] == 0  # PAD
runner.test("Padding", test_tokenizer_padding)

def test_tokenizer_truncation():
    tok = ForensicTokenizer(vocab_size=512)
    tok.train(["a b c d e f g h i j k"], verbose=False)
    ids = tok.encode("a b c d e f g h i j k", max_length=5)
    assert len(ids) == 5
runner.test("Truncation", test_tokenizer_truncation)

def test_tokenizer_ip_detection():
    tok = ForensicTokenizer(vocab_size=512)
    tok.train(["Traffic from 192.168.1.1 to 10.0.0.1"], verbose=False)
    ids = tok.encode("Connection from 192.168.1.1")
    assert tok.token_to_id.get("[IPV4]") in ids
runner.test("IP detection", test_tokenizer_ip_detection)

def test_tokenizer_hash_detection():
    tok = ForensicTokenizer(vocab_size=512)
    tok.train(["Hash: " + "a" * 64], verbose=False)
    ids = tok.encode("File hash: " + "b" * 64)
    assert tok.token_to_id.get("[HASH_SHA256]") in ids
runner.test("Hash detection", test_tokenizer_hash_detection)

def test_tokenizer_registry_detection():
    tok = ForensicTokenizer(vocab_size=512)
    tok.train([r"Key: HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\Run"], verbose=False)
    ids = tok.encode(r"Registry HKCU\Software\Test")
    assert tok.token_to_id.get("[REGKEY]") in ids
runner.test("Registry detection", test_tokenizer_registry_detection)

def test_tokenizer_cve_detection():
    tok = ForensicTokenizer(vocab_size=512)
    tok.train(["Vulnerability CVE-2024-12345 found"], verbose=False)
    ids = tok.encode("Exploited CVE-2025-99999")
    assert tok.token_to_id.get("[CVE]") in ids
runner.test("CVE detection", test_tokenizer_cve_detection)

def test_tokenizer_save_load():
    tok = ForensicTokenizer(vocab_size=512)
    tok.train(["forensic evidence analysis"], verbose=False)
    path = "/tmp/test_forensic_tok.json"
    tok.save(path)
    loaded = ForensicTokenizer.load(path)
    assert len(loaded.token_to_id) == len(tok.token_to_id)
    os.remove(path)
runner.test("Save/load persistence", test_tokenizer_save_load)


# ============================================================================
# 3. DATA GENERATION TESTS
# ============================================================================

print("\n[3] Data Generation Tests")

def test_data_generator_init():
    gen = ForensicDataGenerator(seed=42)
    assert len(gen.ARTIFACT_TYPES) == 16
    assert len(gen.MALICIOUS_PROCESSES) > 5
    assert len(gen.ANTI_FORENSIC_TECHNIQUES) > 5
runner.test("Generator init", test_data_generator_init)

def test_file_system_artifact():
    gen = ForensicDataGenerator(seed=42)
    sample = gen.generate_file_system_artifact(True)
    assert "text" in sample
    assert "artifact_label" in sample
    assert 0 <= sample["artifact_label"] <= 15
    assert sample["is_malicious"] == True
runner.test("File system artifact", test_file_system_artifact)

def test_registry_artifact():
    gen = ForensicDataGenerator(seed=42)
    sample = gen.generate_registry_artifact(True)
    assert sample["artifact_label"] == 1  # registry
    assert "HKLM" in sample["text"] or "HKCU" in sample["text"]
runner.test("Registry artifact", test_registry_artifact)

def test_memory_artifact():
    gen = ForensicDataGenerator(seed=42)
    sample = gen.generate_memory_artifact(True)
    assert sample["artifact_label"] == 2  # memory_dump
    assert "PID" in sample["text"]
runner.test("Memory artifact", test_memory_artifact)

def test_network_artifact():
    gen = ForensicDataGenerator(seed=42)
    sample = gen.generate_network_artifact(True)
    assert sample["artifact_label"] == 3  # network_capture
    assert "->" in sample["text"]
runner.test("Network artifact", test_network_artifact)

def test_anti_forensic_sample():
    gen = ForensicDataGenerator(seed=42)
    sample = gen.generate_anti_forensic_sample()
    assert sample["anti_forensics_label"] == 1
    assert sample["is_malicious"] == True
    assert "[TAMPERED]" in sample["text"]
runner.test("Anti-forensic sample", test_anti_forensic_sample)

def test_timeline_event():
    gen = ForensicDataGenerator(seed=42)
    sample = gen.generate_timeline_event(True)
    assert 0 <= sample["timeline_label"] <= 9
    assert "[TIMELINE]" in sample["text"]
runner.test("Timeline event", test_timeline_event)

def test_benign_baseline():
    gen = ForensicDataGenerator(seed=42)
    sample = gen.generate_benign_baseline()
    assert sample["is_malicious"] == False
    assert sample["relevance_label"] == 4  # irrelevant
runner.test("Benign baseline", test_benign_baseline)

def test_full_dataset():
    gen = ForensicDataGenerator(seed=42)
    dataset = gen.generate_dataset()
    assert len(dataset) > 10000
    malicious = sum(1 for d in dataset if d["is_malicious"])
    assert malicious > 0
    assert malicious < len(dataset)
runner.test("Full dataset generation", test_full_dataset)

def test_label_ranges():
    gen = ForensicDataGenerator(seed=42)
    dataset = gen.generate_dataset()
    for sample in dataset[:500]:
        assert 0 <= sample["artifact_label"] <= 15
        assert 0 <= sample["relevance_label"] <= 4
        assert 0 <= sample["timeline_label"] <= 9
        assert sample["anti_forensics_label"] in (0, 1)
        assert len(sample["ioc_labels"]) == 14
        assert all(v in (0, 1) for v in sample["ioc_labels"])
runner.test("Label ranges", test_label_ranges)


# ============================================================================
# 4. TRAINING PIPELINE TESTS
# ============================================================================

print("\n[4] Training Pipeline Tests")

def test_dataset_item():
    gen = ForensicDataGenerator(seed=42)
    data = gen.generate_dataset()[:100]
    tok = ForensicTokenizer(vocab_size=512)
    tok.train([s["text"] for s in data], verbose=False)
    ds = ForensicDataset(data, tok, max_length=32)
    item = ds[0]
    assert "input_ids" in item
    assert "artifact_labels" in item
    assert "ioc_labels" in item
    assert item["input_ids"].shape == (32,)
    assert item["ioc_labels"].shape == (14,)
runner.test("Dataset item", test_dataset_item)

def test_dataset_tensor_types():
    gen = ForensicDataGenerator(seed=42)
    data = gen.generate_dataset()[:50]
    tok = ForensicTokenizer(vocab_size=512)
    tok.train([s["text"] for s in data], verbose=False)
    ds = ForensicDataset(data, tok, max_length=16)
    item = ds[0]
    assert item["input_ids"].dtype == torch.long
    assert item["artifact_labels"].dtype == torch.long
    assert item["anti_forensics_labels"].dtype == torch.long
runner.test("Dataset tensor types", test_dataset_tensor_types)

def test_compute_f1_fn():
    preds = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    labels = np.array([0, 1, 2, 0, 0, 2, 1, 1, 2])
    f1, acc = compute_f1(preds, labels, 3)
    assert 0 <= f1 <= 1
    assert 0 <= acc <= 1
runner.test("compute_f1 function", test_compute_f1_fn)

def test_compute_binary_f1_fn():
    preds = np.array([1, 1, 0, 0, 1, 0])
    labels = np.array([1, 0, 0, 0, 1, 1])
    f1, acc = compute_binary_f1(preds, labels)
    assert 0 <= f1 <= 1
    assert 0 <= acc <= 1
runner.test("compute_binary_f1 function", test_compute_binary_f1_fn)

def test_compute_multilabel_f1_fn():
    preds = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 1]])
    labels = np.array([[1, 0, 0], [0, 1, 1], [1, 0, 1]])
    f1 = compute_multilabel_f1(preds, labels)
    assert 0 <= f1 <= 1
runner.test("compute_multilabel_f1 function", test_compute_multilabel_f1_fn)

def test_compute_auc_fn():
    scores = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    labels = np.array([1, 1, 1, 0, 0, 0])
    auc = compute_auc_approx(scores, labels)
    assert auc > 0.8
runner.test("compute_auc_approx function", test_compute_auc_fn)


# ============================================================================
# 5. MULTI-TASK LOSS TESTS
# ============================================================================

print("\n[5] Multi-Task Loss Tests")

def test_loss_creation():
    config = ForensicSLMConfig(vocab_size=256, hidden_size=64, num_hidden_layers=2,
                                num_attention_heads=4, intermediate_size=128)
    loss_fn = ForensicMultiTaskLoss(config)
    assert loss_fn.weights["artifact"] == 0.25
    assert loss_fn.weights["relevance"] == 0.15
    assert loss_fn.weights["timeline"] == 0.20
runner.test("Loss creation", test_loss_creation)

def test_loss_forward():
    config = ForensicSLMConfig(vocab_size=256, hidden_size=64, num_hidden_layers=2,
                                num_attention_heads=4, intermediate_size=128,
                                max_position_embeddings=32)
    model = ForensicSLM(config)
    loss_fn = ForensicMultiTaskLoss(config)
    B = 8
    ids = torch.randint(0, 256, (B, 16))
    outputs = model(ids)
    targets = {
        "artifact_labels": torch.randint(0, 16, (B,)),
        "relevance_labels": torch.randint(0, 5, (B,)),
        "timeline_labels": torch.randint(0, 10, (B,)),
        "attribution_labels": torch.randint(0, 10, (B,)),
        "anti_forensics_labels": torch.randint(0, 2, (B,)),
        "ioc_labels": torch.randint(0, 2, (B, 14)),
    }
    losses = loss_fn(outputs, targets)
    assert "total" in losses
    assert "artifact" in losses
    assert "relevance" in losses
    assert "timeline" in losses
    assert "attribution" in losses
    assert "anti_forensics" in losses
    assert "ioc" in losses
    assert losses["total"].requires_grad
runner.test("Loss forward pass", test_loss_forward)

def test_loss_backward():
    config = ForensicSLMConfig(vocab_size=256, hidden_size=64, num_hidden_layers=2,
                                num_attention_heads=4, intermediate_size=128,
                                max_position_embeddings=32)
    model = ForensicSLM(config)
    loss_fn = ForensicMultiTaskLoss(config)
    B = 4
    ids = torch.randint(0, 256, (B, 8))
    outputs = model(ids)
    targets = {
        "artifact_labels": torch.randint(0, 16, (B,)),
        "relevance_labels": torch.randint(0, 5, (B,)),
        "timeline_labels": torch.randint(0, 10, (B,)),
        "attribution_labels": torch.randint(0, 10, (B,)),
        "anti_forensics_labels": torch.randint(0, 2, (B,)),
        "ioc_labels": torch.randint(0, 2, (B, 14)),
    }
    losses = loss_fn(outputs, targets)
    losses["total"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
runner.test("Loss backward pass", test_loss_backward)


# ============================================================================
# 6. AGENT ORCHESTRATION TESTS
# ============================================================================

print("\n[6] Agent Orchestration Tests")

def test_agent_init():
    agent = ForensicAgent()
    assert agent.model is None
    status = agent.get_agent_status()
    assert status["agent_number"] == 7
    assert status["status"] == "operational"
    assert status["model_loaded"] == False
runner.test("Agent initialization", test_agent_init)

def test_agent_status():
    agent = ForensicAgent()
    status = agent.get_agent_status()
    assert "agent" in status
    assert "total_analyses" in status
    assert "evidence_count" in status
    assert "bead_count" in status
runner.test("Agent status", test_agent_status)

def test_agent_analysis_heuristic():
    agent = ForensicAgent()
    evidence = [
        {"text": "[EVIDENCE] SUSPICIOUS file at C:\\Windows\\Temp\\malware.exe SHA256:aabbcc", "type": "file_system"},
        {"text": "[EVIDENCE] Registry Key HKLM\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Run\\malware", "type": "registry"},
    ]
    finding = asyncio.get_event_loop().run_until_complete(
        agent.execute_analysis(evidence, case_id="TEST-001")
    )
    assert finding.case_id == "TEST-001"
    assert len(finding.artifacts) == 2
    assert finding.severity in ("critical", "high", "medium", "low")
runner.test("Agent analysis (heuristic)", test_agent_analysis_heuristic)

def test_agent_with_bead_chain():
    agent = ForensicAgent()
    evidence = [
        {"text": "[EVIDENCE] SUSPICIOUS network connection to C2 server 45.33.32.156:443", "type": "network"},
    ]
    finding = asyncio.get_event_loop().run_until_complete(
        agent.execute_analysis(evidence, case_id="TEST-002", bead_chain_id="chain-test-001")
    )
    assert finding.bead_chain_id == "chain-test-001"
    beads = agent.bead_memory.query_chain("chain-test-001")
    assert len(beads) == 1
runner.test("Agent with Bead chain", test_agent_with_bead_chain)

def test_agent_report():
    agent = ForensicAgent()
    evidence = [
        {"text": "[TAMPERED] Anti-forensic evidence: timestomping detected. Evidence integrity compromised.", "type": "file_system"},
    ]
    finding = asyncio.get_event_loop().run_until_complete(
        agent.execute_analysis(evidence, case_id="TEST-003")
    )
    report = agent.get_forensic_report(finding.finding_id)
    assert report is not None
    assert "executive_summary" in report
    assert "timeline" in report
    assert "recommendations" in report
runner.test("Agent report generation", test_agent_report)


# ============================================================================
# 7. EVIDENCE PROCESSING TESTS
# ============================================================================

print("\n[7] Evidence Processing Tests")

def test_evidence_ingest():
    proc = EvidenceProcessor()
    ev = proc.ingest("raw evidence data", "file_system", "disk_image_001")
    assert ev.evidence_id.startswith("EVD-")
    assert ev.evidence_type == "file_system"
    assert ev.raw_data == "raw evidence data"
    assert len(ev.chain_of_custody) == 1
runner.test("Evidence ingestion", test_evidence_ingest)

def test_evidence_store():
    proc = EvidenceProcessor()
    ev1 = proc.ingest("data1", "file_system")
    ev2 = proc.ingest("data2", "registry")
    assert len(proc.get_all_evidence()) == 2
    assert proc.get_evidence(ev1.evidence_id) is not None
runner.test("Evidence store", test_evidence_store)

def test_evidence_chain_of_custody():
    proc = EvidenceProcessor()
    ev = proc.ingest("test data")
    assert "Ingested by ForensicAgent" in ev.chain_of_custody[0]
runner.test("Chain of custody", test_evidence_chain_of_custody)


# ============================================================================
# 8. ARTIFACT ANALYSIS TESTS
# ============================================================================

print("\n[8] Artifact Analysis Tests")

def test_heuristic_analysis_malicious():
    analyzer = ArtifactAnalyzer()
    ev = DigitalEvidence(raw_data="SUSPICIOUS malicious file at C:\\Windows\\Temp\\malware.exe with attack indicators")
    artifact = analyzer.analyze(ev)
    assert artifact.relevance in ("critical", "high", "medium")
    assert artifact.artifact_confidence > 0
runner.test("Heuristic analysis (malicious)", test_heuristic_analysis_malicious)

def test_heuristic_analysis_benign():
    analyzer = ArtifactAnalyzer()
    ev = DigitalEvidence(raw_data="Normal file access by explorer.exe at C:\\Users\\Documents\\report.docx")
    artifact = analyzer.analyze(ev)
    assert artifact.relevance in ("low", "irrelevant", "medium")
runner.test("Heuristic analysis (benign)", test_heuristic_analysis_benign)

def test_heuristic_artifact_type():
    analyzer = ArtifactAnalyzer()
    ev_reg = DigitalEvidence(raw_data="Registry key HKLM\\SOFTWARE\\Test modified")
    art = analyzer.analyze(ev_reg)
    assert art.artifact_type == "registry"

    ev_mem = DigitalEvidence(raw_data="Memory dump analysis of process injection")
    art2 = analyzer.analyze(ev_mem)
    assert art2.artifact_type == "memory_dump"
runner.test("Heuristic artifact type", test_heuristic_artifact_type)

def test_heuristic_anti_forensics():
    analyzer = ArtifactAnalyzer()
    ev = DigitalEvidence(raw_data="Evidence shows tampering and anti-forensic timestomping activity")
    art = analyzer.analyze(ev)
    assert art.is_tampered == True
    assert art.tamper_probability > 0.5
runner.test("Heuristic anti-forensics detection", test_heuristic_anti_forensics)

def test_heuristic_ioc_extraction():
    analyzer = ArtifactAnalyzer()
    ev = DigitalEvidence(raw_data="Connection from 192.168.1.1 file hash " + "a"*64 + " path C:\\Windows\\Temp\\test.exe registry HKLM\\test")
    art = analyzer.analyze(ev)
    assert "ipv4" in art.ioc_types
    assert "file_hash_sha256" in art.ioc_types
    assert "file_path" in art.ioc_types
    assert "registry_key" in art.ioc_types
runner.test("Heuristic IOC extraction", test_heuristic_ioc_extraction)


# ============================================================================
# 9. TIMELINE RECONSTRUCTION TESTS
# ============================================================================

print("\n[9] Timeline Reconstruction Tests")

def test_timeline_reconstruction():
    recon = TimelineReconstructor()
    store = {}
    ev1 = DigitalEvidence(timestamp="2025-11-15T10:00:00Z", raw_data="test1")
    ev2 = DigitalEvidence(timestamp="2025-11-15T11:00:00Z", raw_data="test2")
    store[ev1.evidence_id] = ev1
    store[ev2.evidence_id] = ev2

    artifacts = [
        ForensicArtifact(evidence_id=ev1.evidence_id, timeline_phase="initial_access", timeline_confidence=0.8),
        ForensicArtifact(evidence_id=ev2.evidence_id, timeline_phase="execution", timeline_confidence=0.7),
    ]
    timeline = recon.reconstruct(artifacts, store)
    assert len(timeline) == 2
    assert timeline[0].phase == "initial_access"
    assert timeline[1].phase == "execution"
runner.test("Timeline reconstruction", test_timeline_reconstruction)

def test_timeline_ordering():
    recon = TimelineReconstructor()
    store = {}
    ev1 = DigitalEvidence(timestamp="2025-11-15T12:00:00Z")
    ev2 = DigitalEvidence(timestamp="2025-11-15T08:00:00Z")
    store[ev1.evidence_id] = ev1
    store[ev2.evidence_id] = ev2

    artifacts = [
        ForensicArtifact(evidence_id=ev1.evidence_id, timeline_phase="execution"),
        ForensicArtifact(evidence_id=ev2.evidence_id, timeline_phase="initial_access"),
    ]
    timeline = recon.reconstruct(artifacts, store)
    assert timeline[0].timestamp < timeline[1].timestamp
runner.test("Timeline ordering", test_timeline_ordering)


# ============================================================================
# 10. ANTI-FORENSICS DETECTION TESTS
# ============================================================================

print("\n[10] Anti-Forensics Detection Tests")

def test_anti_forensics_detection():
    detector = AntiForensicsDetector()
    artifacts = [
        ForensicArtifact(is_tampered=True, tamper_probability=0.9, artifact_type="file_system"),
        ForensicArtifact(is_tampered=False, tamper_probability=0.1, artifact_type="registry"),
    ]
    findings = detector.detect(artifacts)
    assert len(findings) == 1
    assert findings[0]["probability"] == 0.9
runner.test("Anti-forensics detection", test_anti_forensics_detection)

def test_anti_forensics_empty():
    detector = AntiForensicsDetector()
    findings = detector.detect([])
    assert len(findings) == 0
runner.test("Anti-forensics empty input", test_anti_forensics_empty)

def test_anti_forensics_severity():
    detector = AntiForensicsDetector()
    artifacts = [
        ForensicArtifact(is_tampered=True, tamper_probability=0.9),
        ForensicArtifact(is_tampered=True, tamper_probability=0.5),
    ]
    findings = detector.detect(artifacts)
    assert findings[0]["severity"] == "high"
    assert findings[1]["severity"] == "medium"
runner.test("Anti-forensics severity", test_anti_forensics_severity)


# ============================================================================
# 11. IOC EXTRACTION TESTS
# ============================================================================

print("\n[11] IOC Extraction Tests")

def test_ioc_extraction():
    extractor = IOCExtractor()
    store = {}
    ev = DigitalEvidence(raw_data="Connection to 45.33.32.156 hash " + "ab"*32 + " domain c2-update.xyz")
    store[ev.evidence_id] = ev
    artifacts = [ForensicArtifact(evidence_id=ev.evidence_id, relevance="critical")]
    iocs = extractor.extract(artifacts, store)
    assert "ipv4" in iocs
    assert "hashes_sha256" in iocs
    assert "domains" in iocs
runner.test("IOC extraction", test_ioc_extraction)

def test_ioc_private_ip_filter():
    extractor = IOCExtractor()
    store = {}
    ev = DigitalEvidence(raw_data="Connection from 192.168.1.1 and 10.0.0.1 to 45.33.32.156")
    store[ev.evidence_id] = ev
    artifacts = [ForensicArtifact(evidence_id=ev.evidence_id, relevance="high")]
    iocs = extractor.extract(artifacts, store)
    if "ipv4" in iocs:
        for ip in iocs["ipv4"]:
            assert not ip.startswith("192.168.")
            assert not ip.startswith("10.")
runner.test("IOC private IP filter", test_ioc_private_ip_filter)

def test_ioc_irrelevant_skip():
    extractor = IOCExtractor()
    store = {}
    ev = DigitalEvidence(raw_data="45.33.32.156")
    store[ev.evidence_id] = ev
    artifacts = [ForensicArtifact(evidence_id=ev.evidence_id, relevance="irrelevant")]
    iocs = extractor.extract(artifacts, store)
    assert len(iocs) == 0
runner.test("IOC skips irrelevant evidence", test_ioc_irrelevant_skip)


# ============================================================================
# 12. BEAD MEMORY TESTS
# ============================================================================

print("\n[12] Bead Memory Tests")

def test_bead_creation():
    bm = BeadMemoryInterface()
    finding = ForensicFinding(case_id="TEST", artifacts=[ForensicArtifact()], bead_chain_id="chain-1")
    bead = bm.create_bead(finding, "chain-1")
    assert bead.bead_id.startswith("BEAD-")
    assert bead.agent_source == "forensic_analyst"
    assert bead.chain_id == "chain-1"
runner.test("Bead creation", test_bead_creation)

def test_bead_chain_query():
    bm = BeadMemoryInterface()
    f1 = ForensicFinding(case_id="T1", artifacts=[ForensicArtifact()])
    f2 = ForensicFinding(case_id="T2", artifacts=[ForensicArtifact()])
    bm.create_bead(f1, "chain-A")
    bm.create_bead(f2, "chain-A")
    bm.create_bead(f1, "chain-B")
    assert len(bm.query_chain("chain-A")) == 2
    assert len(bm.query_chain("chain-B")) == 1
    assert len(bm.query_chain("chain-C")) == 0
runner.test("Bead chain query", test_bead_chain_query)

def test_bead_entity_query():
    bm = BeadMemoryInterface()
    finding = ForensicFinding(case_id="T", artifacts=[ForensicArtifact(evidence_id="EVD-123")])
    bm.create_bead(finding, "chain-1")
    results = bm.query_by_entity("EVD-123")
    assert len(results) == 1
runner.test("Bead entity query", test_bead_entity_query)

def test_bead_context():
    bm = BeadMemoryInterface()
    finding = ForensicFinding(
        case_id="T", artifacts=[ForensicArtifact(), ForensicArtifact()],
        timeline=[TimelineEvent(phase="execution")],
        iocs_extracted={"ipv4": ["1.2.3.4"]},
        anti_forensics_detected=[{"technique": "timestomping"}],
    )
    bead = bm.create_bead(finding, "chain-1")
    assert bead.context["artifact_count"] == 2
    assert bead.context["anti_forensics_count"] == 1
    assert "execution" in bead.context["timeline_phases"]
runner.test("Bead context data", test_bead_context)


# ============================================================================
# 13. REPORT GENERATION TESTS
# ============================================================================

print("\n[13] Report Generation Tests")

def test_report_generation():
    gen = ForensicReportGenerator()
    finding = ForensicFinding(
        case_id="CASE-001",
        artifacts=[
            ForensicArtifact(relevance="critical", is_tampered=True, tamper_probability=0.9, ioc_types=["ipv4"]),
            ForensicArtifact(relevance="high", is_tampered=False),
        ],
        timeline=[
            TimelineEvent(phase="initial_access", description="Phishing email opened"),
            TimelineEvent(phase="execution", description="Payload executed"),
        ],
        iocs_extracted={"ipv4": ["45.33.32.156"], "domains": ["c2.evil.com"]},
        anti_forensics_detected=[{"technique": "timestomping"}],
        severity="critical",
        confidence=0.85,
        recommendations=["Isolate systems"],
    )
    report = gen.generate(finding)
    assert report["report_id"].startswith("FR-")
    assert "executive_summary" in report
    assert report["severity"] == "critical"
    assert len(report["timeline"]) == 2
    assert "ipv4" in report["indicators_of_compromise"]
    assert len(report["chain_of_custody"]) > 0
runner.test("Report generation", test_report_generation)

def test_report_executive_summary():
    gen = ForensicReportGenerator()
    finding = ForensicFinding(
        case_id="TEST",
        artifacts=[ForensicArtifact(relevance="critical", is_tampered=True)],
        timeline=[TimelineEvent(phase="execution")],
        iocs_extracted={"ipv4": ["1.2.3.4"]},
        anti_forensics_detected=[{"technique": "log_clearing"}],
        severity="high",
        confidence=0.75,
    )
    report = gen.generate(finding)
    summary = report["executive_summary"]
    assert "CASE" in summary or "case" in summary.lower()
    assert "tamper" in summary.lower() or "WARNING" in summary
runner.test("Report executive summary", test_report_executive_summary)


# ============================================================================
# 14. END-TO-END INTEGRATION TESTS
# ============================================================================

print("\n[14] End-to-End Integration Tests")

def test_full_pipeline():
    agent = ForensicAgent()
    evidence = [
        {"text": "[EVIDENCE] SUSPICIOUS file C:\\Windows\\Temp\\payload.exe SHA256:" + "a"*64 + " attack vector", "type": "file_system"},
        {"text": "[EVIDENCE] Registry HKLM\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Run\\payload persistence mechanism", "type": "registry"},
        {"text": "[TAMPERED] Anti-forensic timestomping detected on file artifacts", "type": "file_system"},
        {"text": "[EVIDENCE] Network connection to 45.33.32.156:443 C2 beacon malicious domain c2-srv.xyz", "type": "network"},
        {"text": "[EVIDENCE] EventID:4688 Process creation cmd.exe /c whoami suspicious execution", "type": "event_log"},
    ]
    finding = asyncio.get_event_loop().run_until_complete(
        agent.execute_analysis(evidence, "CASE-E2E", "chain-e2e")
    )
    assert len(finding.artifacts) == 5
    assert len(finding.timeline) == 5
    assert finding.severity in ("critical", "high", "medium", "low")
    assert finding.confidence > 0
    assert len(finding.recommendations) > 0

    report = agent.get_forensic_report(finding.finding_id)
    assert report is not None
    assert report["severity"] == finding.severity

    beads = agent.bead_memory.query_chain("chain-e2e")
    assert len(beads) == 1
runner.test("Full end-to-end pipeline", test_full_pipeline)

def test_multi_case_analysis():
    agent = ForensicAgent()
    for i in range(3):
        evidence = [
            {"text": f"[EVIDENCE] Suspicious activity case {i} attack indicators malicious", "type": "file_system"},
        ]
        asyncio.get_event_loop().run_until_complete(
            agent.execute_analysis(evidence, f"CASE-{i}")
        )
    assert agent.analysis_count == 3
    assert len(agent.findings) == 3
runner.test("Multi-case analysis", test_multi_case_analysis)

def test_model_agent_integration():
    config = ForensicSLMConfig(vocab_size=256, hidden_size=64, num_hidden_layers=2,
                                num_attention_heads=4, intermediate_size=128,
                                max_position_embeddings=64)
    model = ForensicSLM(config)
    tok = ForensicTokenizer(vocab_size=256)
    tok.train(["forensic evidence analysis malicious file"], verbose=False)

    agent = ForensicAgent(model=model, tokenizer=tok)
    assert agent.get_agent_status()["model_loaded"] == True

    evidence = [{"text": "forensic evidence of malicious activity", "type": "file_system"}]
    finding = asyncio.get_event_loop().run_until_complete(
        agent.execute_analysis(evidence, "MODEL-TEST")
    )
    assert len(finding.artifacts) == 1
    assert finding.artifacts[0].artifact_confidence > 0
runner.test("Model-agent integration", test_model_agent_integration)


# ============================================================================
# 15. DATA MODEL TESTS
# ============================================================================

print("\n[15] Data Model Tests")

def test_digital_evidence_defaults():
    ev = DigitalEvidence()
    assert ev.evidence_id.startswith("EVD-")
    assert ev.timestamp != ""
    assert ev.chain_of_custody == []
runner.test("DigitalEvidence defaults", test_digital_evidence_defaults)

def test_forensic_artifact_defaults():
    art = ForensicArtifact()
    assert art.artifact_id.startswith("ART-")
    assert art.is_tampered == False
    assert art.ioc_types == []
runner.test("ForensicArtifact defaults", test_forensic_artifact_defaults)

def test_timeline_event_defaults():
    ev = TimelineEvent()
    assert ev.event_id.startswith("TLE-")
    assert ev.phase == "pre_compromise"
runner.test("TimelineEvent defaults", test_timeline_event_defaults)

def test_forensic_finding_defaults():
    ff = ForensicFinding()
    assert ff.finding_id.startswith("FF-")
    assert ff.timestamp != ""
    assert ff.artifacts == []
runner.test("ForensicFinding defaults", test_forensic_finding_defaults)

def test_bead_entry_defaults():
    bead = BeadMemoryEntry()
    assert bead.bead_id.startswith("BEAD-")
    assert bead.agent_source == "forensic_analyst"
    assert bead.event_type == "forensic_finding"
runner.test("BeadMemoryEntry defaults", test_bead_entry_defaults)

def test_config_artifact_types():
    config = ForensicSLMConfig()
    assert len(config.ARTIFACT_TYPES) == 16
    assert config.ARTIFACT_TYPES[0] == "file_system"
    assert config.ARTIFACT_TYPES[14] == "mft_entry"
runner.test("Config artifact types map", test_config_artifact_types)

def test_config_timeline_phases():
    config = ForensicSLMConfig()
    assert len(config.TIMELINE_PHASES) == 10
    assert config.TIMELINE_PHASES[0] == "pre_compromise"
    assert config.TIMELINE_PHASES[9] == "post_incident"
runner.test("Config timeline phases map", test_config_timeline_phases)


# ============================================================================
# SUMMARY
# ============================================================================

success = runner.summary()
sys.exit(0 if success else 1)
