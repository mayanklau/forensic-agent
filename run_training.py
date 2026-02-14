"""CPU training run for ForensicSLM validation."""
import sys, json, time, gc
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from data.generate_training_data import ForensicDataGenerator
from model.tokenizer import ForensicTokenizer
from model.forensic_slm import ForensicSLM, ForensicSLMConfig, ForensicMultiTaskLoss
from training.train_slm import ForensicDataset, compute_f1, compute_binary_f1, compute_auc_approx, compute_multilabel_f1
from torch.utils.data import DataLoader, random_split

print("=" * 70)
print("  ForensicSLM Training — Agentic SOC v3 | Agent #7")
print("=" * 70)

print("\n[Step 1] Generating forensic training data...")
gen = ForensicDataGenerator(seed=42)
all_data = gen.generate_dataset()
np.random.seed(42)
idx = np.random.choice(len(all_data), size=2500, replace=False)
dataset = [all_data[i] for i in idx]
del all_data; gc.collect()
print(f"  Using {len(dataset):,} samples (subsampled for CPU)")

print("\n[Step 2] Training tokenizer...")
tokenizer = ForensicTokenizer(vocab_size=4096, min_frequency=2)
tokenizer.train([s["text"] for s in dataset], verbose=True)
vocab_sz = len(tokenizer.token_to_id)

print("\n[Step 3] Initializing model...")
config = ForensicSLMConfig(
    vocab_size=vocab_sz, hidden_size=192, num_hidden_layers=3,
    num_attention_heads=6, intermediate_size=768,
    max_position_embeddings=128, hidden_dropout_prob=0.1,
    attention_probs_dropout_prob=0.1,
)
model = ForensicSLM(config)
loss_fn = ForensicMultiTaskLoss(config)
tp = sum(p.numel() for p in model.parameters())

max_len = 96
ds = ForensicDataset(dataset, tokenizer, max_length=max_len)
n = len(ds); nt = int(0.8*n); nv = int(0.1*n); ne = n - nt - nv
tr, va, te = random_split(ds, [nt, nv, ne], generator=torch.Generator().manual_seed(42))
print(f"  Train: {nt} | Val: {nv} | Test: {ne}")

bs = 64
tr_dl = DataLoader(tr, batch_size=bs, shuffle=True)
va_dl = DataLoader(va, batch_size=128, shuffle=False)
te_dl = DataLoader(te, batch_size=128, shuffle=False)

opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.01)
epochs = 15; warmup = 25
total_s = len(tr_dl) * epochs
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s/max(1,warmup)) * max(0.0, 0.5*(1+np.cos(np.pi*max(0,s-warmup)/max(1,total_s-warmup)))))

TK = ["artifact_labels", "relevance_labels", "timeline_labels",
      "attribution_labels", "anti_forensics_labels", "ioc_labels"]

print(f"\n[Step 4] Training ({epochs} epochs, batch={bs}, seq={max_len}, params={tp:,})...\n")

hist = {k: [] for k in ["train_loss","val_loss","val_f1_artifact","val_acc_artifact","val_f1_relevance","val_acc_relevance","val_f1_timeline","val_acc_timeline","val_auc_attribution","val_f1_anti_forensics","val_acc_anti_forensics","val_f1_ioc","lr","time"]}
best_f1, best_ep, pat = 0.0, 0, 0
Path("results").mkdir(exist_ok=True)
t0 = time.time()

for ep in range(epochs):
    et = time.time()
    model.train(); tl_s = 0; nb = 0
    for b in tr_dl:
        opt.zero_grad()
        o = model(b["input_ids"], b["attention_mask"])
        tgt = {k: b[k] for k in TK}
        ls = loss_fn(o, tgt); ls["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()
        tl_s += ls["total"].item(); nb += 1

    model.eval(); vls = 0; vb = 0
    P = {k: [] for k in "ap al rp rl tp tl as2 al2 fp fl ip il".split()}
    with torch.no_grad():
        for b in va_dl:
            o = model(b["input_ids"], b["attention_mask"])
            tgt = {k: b[k] for k in TK}
            ls = loss_fn(o, tgt); vls += ls["total"].item(); vb += 1
            P["ap"].append(o["artifact_logits"].argmax(-1).numpy()); P["al"].append(tgt["artifact_labels"].numpy())
            P["rp"].append(o["relevance_logits"].argmax(-1).numpy()); P["rl"].append(tgt["relevance_labels"].numpy())
            P["tp"].append(o["timeline_logits"].argmax(-1).numpy()); P["tl"].append(tgt["timeline_labels"].numpy())
            P["as2"].append(torch.norm(o["attribution_embeddings"],dim=-1).numpy()); P["al2"].append(tgt["attribution_labels"].numpy())
            P["fp"].append((torch.sigmoid(o["anti_forensics_logits"])>0.5).int().numpy()); P["fl"].append(tgt["anti_forensics_labels"].numpy())
            P["ip"].append((torch.sigmoid(o["ioc_logits"])>0.5).int().numpy()); P["il"].append(tgt["ioc_labels"].numpy())

    C = {k: np.concatenate(v) for k, v in P.items()}
    af1, aa = compute_f1(C["ap"], C["al"], 16)
    rf1, ra = compute_f1(C["rp"], C["rl"], 5)
    tf1, ta = compute_f1(C["tp"], C["tl"], 10)
    attr_auc = compute_auc_approx(C["as2"], (C["al2"]<9).astype(int))
    ff1, fa = compute_binary_f1(C["fp"], C["fl"])
    if1 = compute_multilabel_f1(C["ip"], C["il"])
    elapsed = time.time()-et; lr = sch.get_last_lr()[0]

    for k,v in [("train_loss",tl_s/nb),("val_loss",vls/vb),("val_f1_artifact",af1),("val_acc_artifact",aa),("val_f1_relevance",rf1),("val_acc_relevance",ra),("val_f1_timeline",tf1),("val_acc_timeline",ta),("val_auc_attribution",attr_auc),("val_f1_anti_forensics",ff1),("val_acc_anti_forensics",fa),("val_f1_ioc",if1),("lr",lr),("time",elapsed)]:
        hist[k].append(round(v,4))

    star = ""
    if af1 > best_f1:
        best_f1 = af1; best_ep = ep; pat = 0; star = " ★"
        torch.save({"epoch":ep,"model_state_dict":model.state_dict(),"config":config.__dict__}, "results/best_model.pt")
    else:
        pat += 1

    print(f"Ep {ep+1:2d}/{epochs} | Loss {tl_s/nb:.4f}/{vls/vb:.4f} | ArtF1 {af1:.4f} Acc {aa:.4f} | RelAcc {ra:.4f} | TLF1 {tf1:.4f} | AUC {attr_auc:.4f} | AF_F1 {ff1:.4f} | IOC {if1:.4f} | LR {lr:.1e} | {elapsed:.1f}s{star}")
    if pat >= 6: print(f"\n[Early stopping at epoch {ep+1}]"); break

tt = time.time()-t0
print(f"\nTotal training time: {tt:.1f}s ({tt/60:.1f} min)")

# Test
print(f"\n{'='*70}\n  TEST RESULTS (Best model from epoch {best_ep+1})\n{'='*70}")
ckpt = torch.load("results/best_model.pt", weights_only=False)
model.load_state_dict(ckpt["model_state_dict"]); model.eval()
P = {k: [] for k in "ap al rp rl tp tl as2 al2 fp fl ip il".split()}
tls2=0; tb2=0
with torch.no_grad():
    for b in te_dl:
        o = model(b["input_ids"], b["attention_mask"])
        tgt = {k: b[k] for k in TK}
        ls = loss_fn(o, tgt); tls2 += ls["total"].item(); tb2 += 1
        P["ap"].append(o["artifact_logits"].argmax(-1).numpy()); P["al"].append(tgt["artifact_labels"].numpy())
        P["rp"].append(o["relevance_logits"].argmax(-1).numpy()); P["rl"].append(tgt["relevance_labels"].numpy())
        P["tp"].append(o["timeline_logits"].argmax(-1).numpy()); P["tl"].append(tgt["timeline_labels"].numpy())
        P["as2"].append(torch.norm(o["attribution_embeddings"],dim=-1).numpy()); P["al2"].append(tgt["attribution_labels"].numpy())
        P["fp"].append((torch.sigmoid(o["anti_forensics_logits"])>0.5).int().numpy()); P["fl"].append(tgt["anti_forensics_labels"].numpy())
        P["ip"].append((torch.sigmoid(o["ioc_logits"])>0.5).int().numpy()); P["il"].append(tgt["ioc_labels"].numpy())

C = {k: np.concatenate(v) for k, v in P.items()}
r = {}
r["art_f1"],r["art_acc"] = compute_f1(C["ap"],C["al"],16)
r["rel_f1"],r["rel_acc"] = compute_f1(C["rp"],C["rl"],5)
r["tl_f1"],r["tl_acc"] = compute_f1(C["tp"],C["tl"],10)
r["attr_auc"] = compute_auc_approx(C["as2"],(C["al2"]<9).astype(int))
r["af_f1"],r["af_acc"] = compute_binary_f1(C["fp"],C["fl"])
r["ioc_f1"] = compute_multilabel_f1(C["ip"],C["il"])

print(f"  Artifact Classification F1 (macro):  {r['art_f1']:.4f}")
print(f"  Artifact Classification Accuracy:     {r['art_acc']:.4f}")
print(f"  Evidence Relevance F1 (macro):        {r['rel_f1']:.4f}")
print(f"  Evidence Relevance Accuracy:          {r['rel_acc']:.4f}")
print(f"  Timeline Phase F1 (macro):            {r['tl_f1']:.4f}")
print(f"  Timeline Phase Accuracy:              {r['tl_acc']:.4f}")
print(f"  Attribution AUC-ROC:                  {r['attr_auc']:.4f}")
print(f"  Anti-Forensics Detection F1:          {r['af_f1']:.4f}")
print(f"  Anti-Forensics Detection Accuracy:    {r['af_acc']:.4f}")
print(f"  IOC Extraction F1 (macro):            {r['ioc_f1']:.4f}")
print(f"  Test Loss:                            {tls2/tb2:.4f}")
print(f"{'='*70}")

res = {
    "model": {"name":"ForensicSLM-v3","params":tp,"size_mb":round(model.get_model_size_mb(),2),
              "arch":{"hidden":192,"layers":3,"heads":6,"ffn":768,"vocab":vocab_sz,"seq":max_len,"rope":True}},
    "dataset": {"total":n,"train":nt,"val":nv,"test":ne},
    "training": {"epochs":ep+1,"best_epoch":best_ep+1,"time_s":round(tt,1),"early_stop":pat>=6},
    "test_results": {
        "artifact_classification":{"f1_macro":round(r["art_f1"],4),"accuracy":round(r["art_acc"],4)},
        "evidence_relevance":{"f1_macro":round(r["rel_f1"],4),"accuracy":round(r["rel_acc"],4)},
        "timeline_phase":{"f1_macro":round(r["tl_f1"],4),"accuracy":round(r["tl_acc"],4)},
        "attribution":{"auc_roc":round(r["attr_auc"],4)},
        "anti_forensics":{"f1":round(r["af_f1"],4),"accuracy":round(r["af_acc"],4)},
        "ioc_extraction":{"f1_macro":round(r["ioc_f1"],4)},
        "test_loss":round(tls2/tb2,4),
    },
    "history": hist,
}
with open("results/training_results.json","w") as f: json.dump(res, f, indent=2)
print(f"\n[Saved results/training_results.json]")
