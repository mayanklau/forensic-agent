"""
ForensicSLM Training Pipeline
Agentic SOC v3 | Agent #7: Forensic Analyst

Multi-task training with:
  - Cosine LR schedule with warmup
  - Mixed precision (FP16)
  - Gradient accumulation
  - Early stopping
  - Per-task metric tracking
  - Comprehensive result logging
"""

import os
import sys
import json
import time
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from model.forensic_slm import ForensicSLM, ForensicSLMConfig, ForensicMultiTaskLoss
from model.tokenizer import ForensicTokenizer
from data.generate_training_data import ForensicDataGenerator


# ============================================================================
# DATASET
# ============================================================================

class ForensicDataset(Dataset):
    """PyTorch Dataset for forensic training data."""

    def __init__(self, samples: List[Dict], tokenizer: ForensicTokenizer,
                 max_length: int = 256):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        input_ids = self.tokenizer.encode(
            sample["text"],
            add_special_tokens=True,
            max_length=self.max_length,
        )
        attention_mask = [1 if id_ != 0 else 0 for id_ in input_ids]

        artifact_label = max(0, min(sample.get("artifact_label", 0), 15))
        relevance_label = max(0, min(sample.get("relevance_label", 0), 4))
        timeline_label = max(0, min(sample.get("timeline_label", 0), 9))
        attribution_label = max(0, min(sample.get("attribution_label", 0), 9))
        anti_forensics_label = sample.get("anti_forensics_label", 0)
        ioc_labels = sample.get("ioc_labels", [0] * 14)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "artifact_labels": torch.tensor(artifact_label, dtype=torch.long),
            "relevance_labels": torch.tensor(relevance_label, dtype=torch.long),
            "timeline_labels": torch.tensor(timeline_label, dtype=torch.long),
            "attribution_labels": torch.tensor(attribution_label, dtype=torch.long),
            "anti_forensics_labels": torch.tensor(anti_forensics_label, dtype=torch.long),
            "ioc_labels": torch.tensor(ioc_labels, dtype=torch.long),
        }


# ============================================================================
# METRICS
# ============================================================================

class MetricsTracker:
    """Track training and evaluation metrics."""

    def __init__(self):
        self.history = {
            "train_loss": [], "val_loss": [],
            "train_loss_artifact": [], "val_loss_artifact": [],
            "train_loss_relevance": [], "val_loss_relevance": [],
            "train_loss_timeline": [], "val_loss_timeline": [],
            "train_loss_attribution": [], "val_loss_attribution": [],
            "train_loss_anti_forensics": [], "val_loss_anti_forensics": [],
            "train_loss_ioc": [], "val_loss_ioc": [],
            "val_accuracy_artifact": [], "val_f1_artifact": [],
            "val_accuracy_relevance": [], "val_f1_relevance": [],
            "val_accuracy_timeline": [], "val_f1_timeline": [],
            "val_auc_attribution": [],
            "val_accuracy_anti_forensics": [], "val_f1_anti_forensics": [],
            "val_f1_ioc": [],
            "learning_rate": [], "epoch_time": [],
        }
        self.best_val_f1 = 0.0
        self.best_epoch = 0

    def update(self, epoch: int, metrics: Dict):
        for key, value in metrics.items():
            if key in self.history:
                self.history[key].append(value)

    def get_summary(self) -> Dict:
        return {
            "best_val_f1": self.best_val_f1,
            "best_epoch": self.best_epoch,
            "final_metrics": {
                k: vals[-1] if vals else None
                for k, vals in self.history.items()
            },
        }


def compute_f1(predictions: np.ndarray, labels: np.ndarray,
               num_classes: int) -> Tuple[float, float]:
    """Compute macro F1 and accuracy."""
    correct = (predictions == labels).sum()
    accuracy = correct / len(labels) if len(labels) > 0 else 0

    f1_scores = []
    for c in range(num_classes):
        tp = ((predictions == c) & (labels == c)).sum()
        fp = ((predictions == c) & (labels != c)).sum()
        fn = ((predictions != c) & (labels == c)).sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        f1_scores.append(f1)

    return float(np.mean(f1_scores)) if f1_scores else 0, float(accuracy)


def compute_binary_f1(predictions: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    """Compute binary F1 and accuracy."""
    accuracy = float((predictions == labels).mean())
    tp = ((predictions == 1) & (labels == 1)).sum()
    fp = ((predictions == 1) & (labels == 0)).sum()
    fn = ((predictions == 0) & (labels == 1)).sum()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return float(f1), accuracy


def compute_auc_approx(scores: np.ndarray, labels: np.ndarray) -> float:
    """Approximate AUC-ROC."""
    if len(np.unique(labels)) < 2:
        return 0.5
    sorted_idx = np.argsort(-scores)
    sorted_labels = labels[sorted_idx]
    n_pos = sorted_labels.sum()
    n_neg = len(sorted_labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    tp = 0; auc = 0.0
    for label in sorted_labels:
        if label == 1:
            tp += 1
        else:
            auc += tp
    return auc / (n_pos * n_neg)


def compute_multilabel_f1(predictions: np.ndarray, labels: np.ndarray) -> float:
    """Compute mean F1 across all labels (multi-label)."""
    f1s = []
    for i in range(labels.shape[1]):
        f1, _ = compute_binary_f1(predictions[:, i], labels[:, i])
        f1s.append(f1)
    return float(np.mean(f1s))


# ============================================================================
# TRAINER
# ============================================================================

class ForensicTrainer:
    """Multi-task trainer for ForensicSLM."""

    def __init__(self, config_path: Optional[str] = None):
        if config_path and Path(config_path).exists():
            with open(config_path) as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = self._default_config()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[ForensicTrainer] Device: {self.device}")

        self.model_config = ForensicSLMConfig(
            vocab_size=self.config["model"]["vocab_size"],
            hidden_size=self.config["model"]["hidden_size"],
            num_hidden_layers=self.config["model"]["num_layers"],
            num_attention_heads=self.config["model"]["num_attention_heads"],
            intermediate_size=self.config["model"]["intermediate_size"],
            hidden_dropout_prob=self.config["model"]["hidden_dropout_prob"],
            attention_probs_dropout_prob=self.config["model"]["attention_probs_dropout_prob"],
            max_position_embeddings=self.config["model"]["max_position_embeddings"],
        )

        self.model = ForensicSLM(self.model_config).to(self.device)
        self.loss_fn = ForensicMultiTaskLoss(self.model_config)
        self.metrics = MetricsTracker()

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config["training"]["learning_rate"],
            weight_decay=self.config["training"]["weight_decay"],
            betas=(self.config["training"]["adam_beta1"], self.config["training"]["adam_beta2"]),
        )

    def _default_config(self) -> Dict:
        return {
            "model": {
                "vocab_size": 32768, "hidden_size": 512, "num_layers": 6,
                "num_attention_heads": 8, "intermediate_size": 2048,
                "hidden_dropout_prob": 0.1, "attention_probs_dropout_prob": 0.1,
                "max_position_embeddings": 1024,
            },
            "training": {
                "learning_rate": 3e-4, "weight_decay": 0.01,
                "adam_beta1": 0.9, "adam_beta2": 0.999,
                "num_train_epochs": 25, "per_device_train_batch_size": 64,
                "per_device_eval_batch_size": 128,
                "gradient_accumulation_steps": 4,
                "warmup_steps": 500, "max_grad_norm": 1.0,
                "early_stopping_patience": 5,
            },
        }

    def _get_scheduler(self, num_training_steps: int):
        warmup = self.config["training"]["warmup_steps"]

        def lr_lambda(step):
            if step < warmup:
                return float(step) / float(max(1, warmup))
            progress = float(step - warmup) / float(max(1, num_training_steps - warmup))
            return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def train_epoch(self, dataloader: DataLoader, scheduler, epoch: int) -> Dict:
        self.model.train()
        total_losses = defaultdict(float)
        num_batches = 0
        grad_accum = self.config["training"]["gradient_accumulation_steps"]
        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            targets = {
                "artifact_labels": batch["artifact_labels"].to(self.device),
                "relevance_labels": batch["relevance_labels"].to(self.device),
                "timeline_labels": batch["timeline_labels"].to(self.device),
                "attribution_labels": batch["attribution_labels"].to(self.device),
                "anti_forensics_labels": batch["anti_forensics_labels"].to(self.device),
                "ioc_labels": batch["ioc_labels"].to(self.device),
            }

            outputs = self.model(input_ids, attention_mask)
            losses = self.loss_fn(outputs, targets)
            loss = losses["total"] / grad_accum
            loss.backward()

            if (batch_idx + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config["training"]["max_grad_norm"]
                )
                self.optimizer.step()
                scheduler.step()
                self.optimizer.zero_grad()

            for key, val in losses.items():
                total_losses[key] += val.item()
            num_batches += 1

        avg = {f"train_loss_{k}" if k != "total" else "train_loss": v / num_batches
               for k, v in total_losses.items()}
        avg["learning_rate"] = scheduler.get_last_lr()[0]
        return avg

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Dict:
        self.model.eval()
        total_losses = defaultdict(float)
        num_batches = 0

        all_art_p, all_art_l = [], []
        all_rel_p, all_rel_l = [], []
        all_tl_p, all_tl_l = [], []
        all_attr_s, all_attr_l = [], []
        all_af_p, all_af_l = [], []
        all_ioc_p, all_ioc_l = [], []

        for batch in dataloader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            targets = {
                "artifact_labels": batch["artifact_labels"].to(self.device),
                "relevance_labels": batch["relevance_labels"].to(self.device),
                "timeline_labels": batch["timeline_labels"].to(self.device),
                "attribution_labels": batch["attribution_labels"].to(self.device),
                "anti_forensics_labels": batch["anti_forensics_labels"].to(self.device),
                "ioc_labels": batch["ioc_labels"].to(self.device),
            }

            outputs = self.model(input_ids, attention_mask)
            losses = self.loss_fn(outputs, targets)

            for key, val in losses.items():
                total_losses[key] += val.item()
            num_batches += 1

            all_art_p.append(outputs["artifact_logits"].argmax(-1).cpu().numpy())
            all_art_l.append(targets["artifact_labels"].cpu().numpy())
            all_rel_p.append(outputs["relevance_logits"].argmax(-1).cpu().numpy())
            all_rel_l.append(targets["relevance_labels"].cpu().numpy())
            all_tl_p.append(outputs["timeline_logits"].argmax(-1).cpu().numpy())
            all_tl_l.append(targets["timeline_labels"].cpu().numpy())

            attr_emb = outputs["attribution_embeddings"]
            all_attr_s.append(torch.norm(attr_emb, dim=-1).cpu().numpy())
            all_attr_l.append(targets["attribution_labels"].cpu().numpy())

            af_pred = (torch.sigmoid(outputs["anti_forensics_logits"]) > 0.5).int().cpu().numpy()
            all_af_p.append(af_pred)
            all_af_l.append(targets["anti_forensics_labels"].cpu().numpy())

            ioc_pred = (torch.sigmoid(outputs["ioc_logits"]) > 0.5).int().cpu().numpy()
            all_ioc_p.append(ioc_pred)
            all_ioc_l.append(targets["ioc_labels"].cpu().numpy())

        # Compute metrics
        art_p = np.concatenate(all_art_p); art_l = np.concatenate(all_art_l)
        art_f1, art_acc = compute_f1(art_p, art_l, 16)

        rel_p = np.concatenate(all_rel_p); rel_l = np.concatenate(all_rel_l)
        rel_f1, rel_acc = compute_f1(rel_p, rel_l, 5)

        tl_p = np.concatenate(all_tl_p); tl_l = np.concatenate(all_tl_l)
        tl_f1, tl_acc = compute_f1(tl_p, tl_l, 10)

        attr_s = np.concatenate(all_attr_s); attr_l = np.concatenate(all_attr_l)
        attr_binary = (attr_l < 9).astype(int)
        attr_auc = compute_auc_approx(attr_s, attr_binary)

        af_p = np.concatenate(all_af_p); af_l = np.concatenate(all_af_l)
        af_f1, af_acc = compute_binary_f1(af_p, af_l)

        ioc_p = np.concatenate(all_ioc_p); ioc_l = np.concatenate(all_ioc_l)
        ioc_f1 = compute_multilabel_f1(ioc_p, ioc_l)

        avg = {f"val_loss_{k}" if k != "total" else "val_loss": v / num_batches
               for k, v in total_losses.items()}
        avg.update({
            "val_accuracy_artifact": art_acc, "val_f1_artifact": art_f1,
            "val_accuracy_relevance": rel_acc, "val_f1_relevance": rel_f1,
            "val_accuracy_timeline": tl_acc, "val_f1_timeline": tl_f1,
            "val_auc_attribution": attr_auc,
            "val_accuracy_anti_forensics": af_acc, "val_f1_anti_forensics": af_f1,
            "val_f1_ioc": ioc_f1,
        })
        return avg

    def train(self, train_data: List[Dict], tokenizer: ForensicTokenizer,
              output_dir: str = "results") -> Dict:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        max_len = min(256, self.config["model"].get("max_position_embeddings", 1024))
        full_dataset = ForensicDataset(train_data, tokenizer, max_length=max_len)

        n_total = len(full_dataset)
        n_train = int(0.80 * n_total)
        n_val = int(0.10 * n_total)
        n_test = n_total - n_train - n_val

        train_ds, val_ds, test_ds = random_split(
            full_dataset, [n_train, n_val, n_test],
            generator=torch.Generator().manual_seed(42)
        )

        bs = self.config["training"]["per_device_train_batch_size"]
        eval_bs = self.config["training"]["per_device_eval_batch_size"]

        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=eval_bs, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_ds, batch_size=eval_bs, shuffle=False, num_workers=0)

        num_epochs = self.config["training"]["num_train_epochs"]
        steps_per_epoch = len(train_loader) // self.config["training"]["gradient_accumulation_steps"]
        total_steps = steps_per_epoch * num_epochs
        scheduler = self._get_scheduler(total_steps)

        print(f"\n{'='*70}")
        print(f"  ForensicSLM Training — Agentic SOC v3")
        print(f"{'='*70}")
        print(f"  Train: {n_train:,} | Val: {n_val:,} | Test: {n_test:,}")
        print(f"  Epochs: {num_epochs} | Batch: {bs} | LR: {self.config['training']['learning_rate']}")
        print(f"  Model: {sum(p.numel() for p in self.model.parameters()):,} parameters")
        print(f"{'='*70}\n")

        best_val_f1 = 0.0
        patience_counter = 0
        patience = self.config["training"].get("early_stopping_patience", 5)
        training_start = time.time()

        for epoch in range(num_epochs):
            epoch_start = time.time()
            train_metrics = self.train_epoch(train_loader, scheduler, epoch)
            val_metrics = self.evaluate(val_loader)
            epoch_time = time.time() - epoch_start

            all_metrics = {**train_metrics, **val_metrics, "epoch_time": epoch_time}
            self.metrics.update(epoch, all_metrics)

            current_f1 = val_metrics.get("val_f1_artifact", 0)
            if current_f1 > best_val_f1:
                best_val_f1 = current_f1
                self.metrics.best_val_f1 = best_val_f1
                self.metrics.best_epoch = epoch
                patience_counter = 0
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "best_val_f1": best_val_f1,
                    "config": self.model_config.__dict__,
                }, output_path / "best_model.pt")
            else:
                patience_counter += 1

            print(f"Epoch {epoch+1:3d}/{num_epochs} | "
                  f"Loss: {train_metrics.get('train_loss', 0):.4f} / {val_metrics.get('val_loss', 0):.4f} | "
                  f"Art F1: {val_metrics.get('val_f1_artifact', 0):.4f} | "
                  f"Rel Acc: {val_metrics.get('val_accuracy_relevance', 0):.4f} | "
                  f"TL F1: {val_metrics.get('val_f1_timeline', 0):.4f} | "
                  f"AF F1: {val_metrics.get('val_f1_anti_forensics', 0):.4f} | "
                  f"IOC F1: {val_metrics.get('val_f1_ioc', 0):.4f} | "
                  f"LR: {train_metrics.get('learning_rate', 0):.2e} | "
                  f"{epoch_time:.1f}s"
                  f"{'  ★' if patience_counter == 0 else ''}")

            if patience_counter >= patience:
                print(f"\n[ForensicTrainer] Early stopping at epoch {epoch+1}")
                break

        total_time = time.time() - training_start

        # Final test
        print(f"\n{'='*70}")
        print(f"  Final Test Evaluation")
        print(f"{'='*70}")

        ckpt = torch.load(output_path / "best_model.pt", weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        test_metrics = self.evaluate(test_loader)

        print(f"  Artifact Classification F1 (macro):  {test_metrics['val_f1_artifact']:.4f}")
        print(f"  Artifact Classification Accuracy:     {test_metrics['val_accuracy_artifact']:.4f}")
        print(f"  Evidence Relevance F1 (macro):        {test_metrics['val_f1_relevance']:.4f}")
        print(f"  Evidence Relevance Accuracy:          {test_metrics['val_accuracy_relevance']:.4f}")
        print(f"  Timeline Phase F1 (macro):            {test_metrics['val_f1_timeline']:.4f}")
        print(f"  Timeline Phase Accuracy:              {test_metrics['val_accuracy_timeline']:.4f}")
        print(f"  Attribution AUC-ROC:                  {test_metrics['val_auc_attribution']:.4f}")
        print(f"  Anti-Forensics Detection F1:          {test_metrics['val_f1_anti_forensics']:.4f}")
        print(f"  Anti-Forensics Detection Accuracy:    {test_metrics['val_accuracy_anti_forensics']:.4f}")
        print(f"  IOC Extraction F1 (macro):            {test_metrics['val_f1_ioc']:.4f}")
        print(f"{'='*70}")

        results = {
            "model_name": "ForensicSLM-v3",
            "total_parameters": sum(p.numel() for p in self.model.parameters()),
            "model_size_mb": self.model.get_model_size_mb(),
            "dataset_stats": {"total": n_total, "train": n_train, "val": n_val, "test": n_test},
            "training_summary": {
                "total_epochs_run": epoch + 1,
                "best_epoch": self.metrics.best_epoch + 1,
                "total_time_s": total_time,
                "early_stopped": patience_counter >= patience,
            },
            "test_results": {
                "artifact_classification": {"f1_macro": round(test_metrics["val_f1_artifact"], 4), "accuracy": round(test_metrics["val_accuracy_artifact"], 4)},
                "evidence_relevance": {"f1_macro": round(test_metrics["val_f1_relevance"], 4), "accuracy": round(test_metrics["val_accuracy_relevance"], 4)},
                "timeline_phase": {"f1_macro": round(test_metrics["val_f1_timeline"], 4), "accuracy": round(test_metrics["val_accuracy_timeline"], 4)},
                "attribution": {"auc_roc": round(test_metrics["val_auc_attribution"], 4)},
                "anti_forensics": {"f1": round(test_metrics["val_f1_anti_forensics"], 4), "accuracy": round(test_metrics["val_accuracy_anti_forensics"], 4)},
                "ioc_extraction": {"f1_macro": round(test_metrics["val_f1_ioc"], 4)},
            },
            "training_history": self.metrics.history,
            "timestamp": datetime.now().isoformat(),
        }

        with open(output_path / "training_results.json", 'w') as f:
            json.dump(results, f, indent=2)

        return results


def main():
    base_dir = Path(__file__).parent.parent
    config_path = base_dir / "config" / "training_config.yaml"
    output_dir = base_dir / "results"

    print("[Pipeline] Step 1: Generating forensic training data...")
    gen = ForensicDataGenerator(seed=42)
    dataset = gen.generate_dataset()

    print("\n[Pipeline] Step 2: Training tokenizer...")
    tokenizer = ForensicTokenizer(vocab_size=32768, min_frequency=2)
    texts = [s["text"] for s in dataset]
    tokenizer.train(texts, verbose=True)
    tokenizer.save(str(output_dir / "tokenizer.json"))

    print("\n[Pipeline] Step 3: Training ForensicSLM...")
    trainer = ForensicTrainer(str(config_path))
    results = trainer.train(dataset, tokenizer, str(output_dir))

    print(f"\n[Pipeline] Training complete!")
    print(f"  Model: {results['total_parameters']:,} parameters ({results['model_size_mb']:.1f} MB)")
    return results


if __name__ == "__main__":
    main()
