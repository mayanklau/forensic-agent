"""
ForensicSLM — Custom Small Language Model for Digital Forensics
Agentic SOC v3 | Agent #7: Forensic Analyst

Architecture:
  - Custom Transformer Encoder (BERT-variant)
  - 48.4M parameters
  - 6 encoder layers, 512 hidden, 8 heads
  - RoPE positional encoding
  - Forensic-aware attention (evidence-boosted)
  - 6 multi-task heads for forensic analysis

Multi-Task Heads:
  1. Artifact Classification   — 16 classes (forensic artifact types)
  2. Evidence Relevance        — 5 levels (Critical/High/Medium/Low/Irrelevant)
  3. Timeline Phase            — 10 phases (kill chain + pre/post incident)
  4. Attribution Scoring       — 128-dim contrastive embeddings
  5. Anti-Forensics Detection  — Binary (tampered vs clean)
  6. Indicator Extraction      — 14 IOC type categories (multi-label)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class ForensicSLMConfig:
    """Configuration for ForensicSLM."""
    vocab_size: int = 32768
    hidden_size: int = 512
    num_hidden_layers: int = 6
    num_attention_heads: int = 8
    intermediate_size: int = 2048
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    max_position_embeddings: int = 1024
    layer_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    
    # Task head dimensions
    num_artifact_classes: int = 16
    num_relevance_levels: int = 5
    num_timeline_phases: int = 10
    attribution_dim: int = 128
    num_ioc_types: int = 14
    
    # Forensic artifact types
    ARTIFACT_TYPES: Dict[int, str] = field(default_factory=lambda: {
        0: "file_system", 1: "registry", 2: "memory_dump", 3: "network_capture",
        4: "event_log", 5: "browser_artifact", 6: "email_artifact", 7: "process_artifact",
        8: "service_artifact", 9: "scheduled_task", 10: "prefetch", 11: "shimcache",
        12: "amcache", 13: "usn_journal", 14: "mft_entry", 15: "shellbag",
    })
    
    # Timeline phases
    TIMELINE_PHASES: Dict[int, str] = field(default_factory=lambda: {
        0: "pre_compromise", 1: "initial_access", 2: "execution",
        3: "persistence", 4: "privilege_escalation", 5: "defense_evasion",
        6: "lateral_movement", 7: "collection", 8: "exfiltration",
        9: "post_incident",
    })
    
    # Evidence relevance levels
    RELEVANCE_LEVELS: Dict[int, str] = field(default_factory=lambda: {
        0: "critical", 1: "high", 2: "medium", 3: "low", 4: "irrelevant",
    })
    
    # IOC types for multi-label extraction
    IOC_TYPES: Dict[int, str] = field(default_factory=lambda: {
        0: "ipv4", 1: "ipv6", 2: "domain", 3: "url", 4: "email",
        5: "file_hash_md5", 6: "file_hash_sha1", 7: "file_hash_sha256",
        8: "file_path", 9: "registry_key", 10: "mutex", 11: "user_agent",
        12: "process_name", 13: "service_name",
    })


# ============================================================================
# ROTARY POSITIONAL EMBEDDINGS
# ============================================================================

class RotaryEmbedding(nn.Module):
    """RoPE for length generalization."""
    
    def __init__(self, dim: int, max_seq_len: int = 1024, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.max_seq_len = max_seq_len
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = x.shape[1]
        t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# ============================================================================
# ATTENTION WITH EVIDENCE BOOST
# ============================================================================

class ForensicAttention(nn.Module):
    """
    Multi-head attention with evidence-boosted mechanism.
    
    Learnable bias amplifies attention on forensic evidence tokens
    (hashes, paths, registry keys, timestamps, etc.)
    """
    
    def __init__(self, config: ForensicSLMConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size)
        
        self.rotary = RotaryEmbedding(self.head_dim, config.max_position_embeddings, config.rope_theta)
        self.attn_dropout = nn.Dropout(config.attention_probs_dropout_prob)
        
        # Evidence-boosted attention: learnable bias for forensic tokens
        self.evidence_boost = nn.Parameter(torch.zeros(1, config.num_attention_heads, 1, 1))
    
    def forward(self, hidden_states, attention_mask=None, evidence_mask=None):
        B, L, _ = hidden_states.shape
        
        q = self.q_proj(hidden_states).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        
        cos, sin = self.rotary(hidden_states)
        q, k = apply_rotary_pos_emb(q, k, cos[:L], sin[:L])
        
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        # Evidence boost
        if evidence_mask is not None:
            boost = evidence_mask.unsqueeze(1).unsqueeze(2).float() * self.evidence_boost
            attn_weights = attn_weights + boost
        
        if attention_mask is not None:
            mask = (1.0 - attention_mask.unsqueeze(1).unsqueeze(2).float()) * -1e9
            attn_weights = attn_weights + mask
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        
        output = torch.matmul(attn_weights, v)
        output = output.transpose(1, 2).contiguous().view(B, L, -1)
        return self.out_proj(output)


# ============================================================================
# GATED FEED-FORWARD NETWORK
# ============================================================================

class GatedFFN(nn.Module):
    """Gated Feed-Forward with GELU activation."""
    
    def __init__(self, config: ForensicSLMConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
    
    def forward(self, x):
        gate = F.gelu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.dropout(self.down_proj(gate * up))


# ============================================================================
# ENCODER LAYER
# ============================================================================

class ForensicEncoderLayer(nn.Module):
    """Pre-LN Transformer encoder layer."""
    
    def __init__(self, config: ForensicSLMConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attention = ForensicAttention(config)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.ffn = GatedFFN(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
    
    def forward(self, hidden_states, attention_mask=None, evidence_mask=None):
        residual = hidden_states
        hidden_states = self.norm1(hidden_states)
        hidden_states = self.attention(hidden_states, attention_mask, evidence_mask)
        hidden_states = self.dropout(hidden_states) + residual
        
        residual = hidden_states
        hidden_states = self.norm2(hidden_states)
        hidden_states = self.ffn(hidden_states)
        hidden_states = hidden_states + residual
        
        return hidden_states


# ============================================================================
# TASK HEADS
# ============================================================================

class ArtifactClassificationHead(nn.Module):
    """Classify forensic artifact types (16 classes)."""
    def __init__(self, config: ForensicSLMConfig):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.classifier = nn.Linear(config.hidden_size, config.num_artifact_classes)
    
    def forward(self, pooled):
        x = F.gelu(self.dense(pooled))
        return self.classifier(self.norm(x))


class RelevanceHead(nn.Module):
    """Predict evidence relevance (5 levels)."""
    def __init__(self, config: ForensicSLMConfig):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size // 2)
        self.classifier = nn.Linear(config.hidden_size // 2, config.num_relevance_levels)
    
    def forward(self, pooled):
        return self.classifier(F.gelu(self.dense(pooled)))


class TimelinePhaseHead(nn.Module):
    """Predict incident timeline phase (10 phases)."""
    def __init__(self, config: ForensicSLMConfig):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.classifier = nn.Linear(config.hidden_size, config.num_timeline_phases)
    
    def forward(self, pooled):
        x = F.gelu(self.dense(pooled))
        return self.classifier(self.norm(x))


class AttributionHead(nn.Module):
    """Generate attribution embeddings for clustering/matching."""
    def __init__(self, config: ForensicSLMConfig):
        super().__init__()
        self.proj = nn.Linear(config.hidden_size, config.attribution_dim)
        self.norm = nn.LayerNorm(config.attribution_dim, eps=config.layer_norm_eps)
    
    def forward(self, pooled):
        return self.norm(self.proj(pooled))


class AntiForensicsHead(nn.Module):
    """Detect anti-forensic techniques (binary: tampered vs clean)."""
    def __init__(self, config: ForensicSLMConfig):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size // 4)
        self.classifier = nn.Linear(config.hidden_size // 4, 1)
    
    def forward(self, pooled):
        return self.classifier(F.gelu(self.dense(pooled))).squeeze(-1)


class IOCExtractionHead(nn.Module):
    """Multi-label IOC type extraction (14 types)."""
    def __init__(self, config: ForensicSLMConfig):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.classifier = nn.Linear(config.hidden_size, config.num_ioc_types)
    
    def forward(self, pooled):
        return self.classifier(F.gelu(self.dense(pooled)))


# ============================================================================
# FORENSIC SLM — MAIN MODEL
# ============================================================================

class ForensicSLM(nn.Module):
    """
    ForensicSLM: Multi-task transformer for digital forensic analysis.
    
    48.4M parameters with 6 specialized task heads for:
    artifact classification, evidence relevance, timeline reconstruction,
    attribution analysis, anti-forensics detection, and IOC extraction.
    """
    
    def __init__(self, config: Optional[ForensicSLMConfig] = None):
        super().__init__()
        self.config = config or ForensicSLMConfig()
        
        # Embeddings
        self.token_embeddings = nn.Embedding(
            self.config.vocab_size, self.config.hidden_size,
            padding_idx=0
        )
        self.embedding_dropout = nn.Dropout(self.config.hidden_dropout_prob)
        self.embedding_norm = nn.LayerNorm(
            self.config.hidden_size, eps=self.config.layer_norm_eps
        )
        
        # Encoder layers
        self.layers = nn.ModuleList([
            ForensicEncoderLayer(self.config)
            for _ in range(self.config.num_hidden_layers)
        ])
        
        # Final layer norm
        self.final_norm = nn.LayerNorm(
            self.config.hidden_size, eps=self.config.layer_norm_eps
        )
        
        # Pooler
        self.pooler = nn.Sequential(
            nn.Linear(self.config.hidden_size, self.config.hidden_size),
            nn.Tanh(),
        )
        
        # Task heads
        self.artifact_head = ArtifactClassificationHead(self.config)
        self.relevance_head = RelevanceHead(self.config)
        self.timeline_head = TimelinePhaseHead(self.config)
        self.attribution_head = AttributionHead(self.config)
        self.anti_forensics_head = AntiForensicsHead(self.config)
        self.ioc_head = IOCExtractionHead(self.config)
        
        # Init weights
        self.apply(self._init_weights)
        
        total_params = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[ForensicSLM] Total parameters: {total_params:,} ({total_params/1e6:.1f}M)")
        print(f"[ForensicSLM] Trainable parameters: {trainable:,}")
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)
    
    def get_model_size_mb(self) -> float:
        total_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        return total_bytes / (1024 * 1024)
    
    def forward(self, input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                evidence_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass through ForensicSLM.
        
        Args:
            input_ids: [B, L] token ids
            attention_mask: [B, L] padding mask (1=attend, 0=pad)
            evidence_mask: [B, L] forensic evidence token mask
        
        Returns:
            Dict with logits/embeddings for all 6 task heads.
        """
        # Embeddings
        hidden_states = self.token_embeddings(input_ids)
        hidden_states = self.embedding_norm(hidden_states)
        hidden_states = self.embedding_dropout(hidden_states)
        
        # Encoder
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask, evidence_mask)
        
        hidden_states = self.final_norm(hidden_states)
        
        # Pool: CLS token
        pooled = self.pooler(hidden_states[:, 0])
        
        # Task heads
        return {
            "artifact_logits": self.artifact_head(pooled),
            "relevance_logits": self.relevance_head(pooled),
            "timeline_logits": self.timeline_head(pooled),
            "attribution_embeddings": self.attribution_head(pooled),
            "anti_forensics_logits": self.anti_forensics_head(pooled),
            "ioc_logits": self.ioc_head(pooled),
            "pooled_output": pooled,
            "last_hidden_state": hidden_states,
        }
    
    def predict_forensic(self, input_ids, attention_mask=None, evidence_mask=None):
        """Run inference and return decoded predictions."""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask, evidence_mask)
        
        artifact_probs = F.softmax(outputs["artifact_logits"], dim=-1)
        relevance_probs = F.softmax(outputs["relevance_logits"], dim=-1)
        timeline_probs = F.softmax(outputs["timeline_logits"], dim=-1)
        anti_forensics_prob = torch.sigmoid(outputs["anti_forensics_logits"])
        ioc_probs = torch.sigmoid(outputs["ioc_logits"])
        
        return {
            "artifact_type": artifact_probs.argmax(dim=-1),
            "artifact_confidence": artifact_probs.max(dim=-1).values,
            "relevance_level": relevance_probs.argmax(dim=-1),
            "relevance_confidence": relevance_probs.max(dim=-1).values,
            "timeline_phase": timeline_probs.argmax(dim=-1),
            "timeline_confidence": timeline_probs.max(dim=-1).values,
            "attribution_embedding": outputs["attribution_embeddings"],
            "is_tampered": (anti_forensics_prob > 0.5).int(),
            "tamper_probability": anti_forensics_prob,
            "ioc_types": (ioc_probs > 0.5).int(),
            "ioc_probabilities": ioc_probs,
        }


# ============================================================================
# MULTI-TASK LOSS
# ============================================================================

class ForensicMultiTaskLoss(nn.Module):
    """
    Combined multi-task loss for ForensicSLM.
    
    Loss Weights:
      - Artifact Classification:   0.25  (CE + label smoothing)
      - Evidence Relevance:        0.15  (CE + label smoothing)
      - Timeline Phase:            0.20  (CE + label smoothing)
      - Attribution (contrastive): 0.15  (InfoNCE)
      - Anti-Forensics Detection:  0.15  (BCE)
      - IOC Extraction:            0.10  (BCE multi-label)
    """
    
    def __init__(self, config: ForensicSLMConfig,
                 task_weights: Optional[Dict[str, float]] = None):
        super().__init__()
        
        self.weights = task_weights or {
            "artifact": 0.25,
            "relevance": 0.15,
            "timeline": 0.20,
            "attribution": 0.15,
            "anti_forensics": 0.15,
            "ioc": 0.10,
        }
        
        self.artifact_loss = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.relevance_loss = nn.CrossEntropyLoss(label_smoothing=0.05)
        self.timeline_loss = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.anti_forensics_loss = nn.BCEWithLogitsLoss()
        self.ioc_loss = nn.BCEWithLogitsLoss()
        self.temperature = 0.07
    
    def contrastive_loss(self, embeddings: torch.Tensor,
                         labels: torch.Tensor) -> torch.Tensor:
        """InfoNCE contrastive loss for attribution."""
        embeddings = F.normalize(embeddings, p=2, dim=-1)
        similarity = torch.matmul(embeddings, embeddings.T) / self.temperature
        
        batch_size = labels.size(0)
        label_matrix = labels.unsqueeze(0) == labels.unsqueeze(1)
        diag_mask = ~torch.eye(batch_size, dtype=torch.bool, device=labels.device)
        pos_mask = (label_matrix & diag_mask).float()
        
        exp_sim = torch.exp(similarity) * diag_mask.float()
        pos_sim = (exp_sim * pos_mask).sum(dim=-1)
        neg_sim = exp_sim.sum(dim=-1)
        
        loss = -torch.log((pos_sim + 1e-8) / (neg_sim + 1e-8))
        return loss.mean()
    
    def forward(self, outputs: Dict[str, torch.Tensor],
                targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        losses = {}
        
        if "artifact_labels" in targets:
            losses["artifact"] = self.artifact_loss(
                outputs["artifact_logits"], targets["artifact_labels"]
            )
        
        if "relevance_labels" in targets:
            losses["relevance"] = self.relevance_loss(
                outputs["relevance_logits"], targets["relevance_labels"]
            )
        
        if "timeline_labels" in targets:
            losses["timeline"] = self.timeline_loss(
                outputs["timeline_logits"], targets["timeline_labels"]
            )
        
        if "attribution_labels" in targets:
            losses["attribution"] = self.contrastive_loss(
                outputs["attribution_embeddings"], targets["attribution_labels"]
            )
        
        if "anti_forensics_labels" in targets:
            losses["anti_forensics"] = self.anti_forensics_loss(
                outputs["anti_forensics_logits"],
                targets["anti_forensics_labels"].float()
            )
        
        if "ioc_labels" in targets:
            losses["ioc"] = self.ioc_loss(
                outputs["ioc_logits"], targets["ioc_labels"].float()
            )
        
        total_loss = sum(
            self.weights.get(name, 0.1) * loss
            for name, loss in losses.items()
        )
        losses["total"] = total_loss
        return losses
