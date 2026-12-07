import csv
import json
import os
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import PipelineConfigV2, get_default_config


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _plot_sft_curves(cfg: PipelineConfigV2, charts_dir: str) -> Optional[str]:
    log = _read_json(cfg.resolve_file(os.path.join(cfg.metrics_dir, "sft_trainer_log.json")))
    if not log or not log.get("log_history"):
        return None

    hist = log["log_history"]
    tr_steps = [h["step"] for h in hist if "loss" in h]
    tr_loss = [h["loss"] for h in hist if "loss" in h]
    ev_steps = [h["step"] for h in hist if "eval_loss" in h]
    ev_loss = [h["eval_loss"] for h in hist if "eval_loss" in h]
    lr_steps = [h["step"] for h in hist if "learning_rate" in h]
    lr_vals = [h["learning_rate"] for h in hist if "learning_rate" in h]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    axes[0].plot(tr_steps, tr_loss, label="Train Loss (label_smoothing=0.10)", color="#2563eb", lw=2)
    if ev_steps:
        axes[0].plot(ev_steps, ev_loss, "o-", label="Val Loss", color="#dc2626", lw=2)
    axes[0].set_title("Phase 1 SFT (2 Epochs on 20k Gold PDF Pages)")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    if lr_steps:
        axes[1].plot(lr_steps, lr_vals, color="#059669", lw=2)
    axes[1].set_title("SFT Learning Rate Schedule (Cosine)")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("LR")
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    out = os.path.join(charts_dir, "01_sft_training_curves.png")
    plt.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _plot_grpo_curves(cfg: PipelineConfigV2, charts_dir: str) -> Optional[str]:
    log = _read_json(cfg.resolve_file(os.path.join(cfg.metrics_dir, "grpo_trainer_log.json")))
    if not log or not log.get("log_history"):
        return None

    hist = log["log_history"]
    steps = [h["step"] for h in hist if "reward" in h or "rewards/reward_evise_fcr" in h]
    if not steps:
        steps = [h["step"] for h in hist if "loss" in h]
    if not steps:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)

    # Left: Total reward & component rewards
    rew_keys = [
        ("reward", "Total Reward", "#111827"),
        ("rewards/reward_evise_fcr", "EViSE F/R/C", "#2563eb"),
        ("rewards/reward_numeric_faith", "Numeric Faith", "#059669"),
        ("rewards/reward_entity_faith", "Entity/ProperNoun Faith", "#d97706"),
        ("rewards/reward_anti_copy_style", "Anti-Copy & Style", "#7c3aed"),
    ]
    plotted_any = False
    for key, label, color in rew_keys:
        xs = [h["step"] for h in hist if key in h]
        ys = [h[key] for h in hist if key in h]
        if xs:
            axes[0].plot(xs, ys, label=label, color=color, lw=2)
            plotted_any = True
    axes[0].set_title("Phase 2 Online GRPO — Multi-Component Rewards")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Reward")
    axes[0].grid(alpha=0.25)
    if plotted_any:
        axes[0].legend(fontsize=8)

    # Right: KL Divergence / Loss
    kl_xs = [h["step"] for h in hist if "kl" in h]
    kl_ys = [h["kl"] for h in hist if "kl" in h]
    loss_xs = [h["step"] for h in hist if "loss" in h]
    loss_ys = [h["loss"] for h in hist if "loss" in h]
    if kl_xs:
        axes[1].plot(kl_xs, kl_ys, label="KL vs SFT Ref", color="#dc2626", lw=2)
    elif loss_xs:
        axes[1].plot(loss_xs, loss_ys, label="GRPO Loss", color="#dc2626", lw=2)
    axes[1].set_title("Phase 2 Online GRPO — KL Divergence / Loss")
    axes[1].set_xlabel("Step")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    plt.tight_layout()
    out = os.path.join(charts_dir, "02_grpo_reward_curves.png")
    plt.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _plot_filter_funnel(cfg: PipelineConfigV2, charts_dir: str) -> Optional[str]:
    stats = _read_json(cfg.resolve_file(os.path.join(cfg.metrics_dir, "filter_stats.json")))
    if not stats:
        return None

    labels = ["Raw Teacher\n32B Labels", "Tier 1 Strict\nPassed", "Selected Gold\nDataset", "SFT Train", "SFT Val"]
    vals = [
        stats.get("raw_input_count", 0),
        stats.get("tier1_strict_passed", 0),
        stats.get("gold_total", 0),
        stats.get("sft_train_count", 0),
        stats.get("sft_val_count", 0),
    ]
    colors = ["#64748b", "#0ea5e9", "#10b981", "#2563eb", "#f59e0b"]

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    bars = ax.bar(labels, vals, color=colors, width=0.58)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.015, f"{v:,}", ha="center", fontweight="bold")
    ax.set_title(
        f"Stage 2 Data Quality Funnel (Gold EViSE-F={stats.get('gold_avg_evise_F', 0):.3f}, "
        f"Num Verified={stats.get('gold_num_verified_pct', 0):.1f}%)"
    )
    ax.set_ylabel("Samples")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out = os.path.join(charts_dir, "03_dataset_filter_funnel.png")
    plt.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _plot_stage_comparison(stages: List[Dict[str, Any]], charts_dir: str) -> List[str]:
    if not stages:
        return []
    saved: List[str] = []
    names = [s["label"] for s in stages]
    x = np.arange(len(names))
    w = 0.24

    # Chart 4: Vi-ROUGE & ROUGE-1.5.5
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=160)
    for ax, prefix, title in [
        (axes[0], "", "Vietnamese Unicode Syllable ROUGE (%)"),
        (axes[1], "r155_", "ROUGE-1.5.5 (BARTpho/ViT5 Leaderboard Standard, %)"),
    ]:
        r1 = [s.get(f"{prefix}rouge1_f1", 0.0) for s in stages]
        r2 = [s.get(f"{prefix}rouge2_f1", 0.0) for s in stages]
        rl = [s.get(f"{prefix}rougeL_f1", 0.0) for s in stages]
        ax.bar(x - w, r1, w, label="ROUGE-1", color="#2563eb")
        ax.bar(x, r2, w, label="ROUGE-2", color="#10b981")
        ax.bar(x + w, rl, w, label="ROUGE-L", color="#f59e0b")
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_title(title)
        ax.set_ylabel("F1 Score (%)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    plt.tight_layout()
    p4 = os.path.join(charts_dir, "04_rouge_stage_comparison.png")
    plt.savefig(p4, dpi=160)
    plt.close(fig)
    saved.append(p4)

    # Chart 5: EViSE F/C/R & Faithfulness / Anti-Copy
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=160)
    ef = [s.get("evise_faithfulness", 0.0) for s in stages]
    ec = [s.get("evise_coherence", 0.0) for s in stages]
    er = [s.get("evise_relevance", 0.0) for s in stages]
    axes[0].bar(x - w, ef, w, label="EViSE Faithfulness", color="#16a34a")
    axes[0].bar(x, ec, w, label="EViSE Coherence", color="#0284c7")
    axes[0].bar(x + w, er, w, label="EViSE Relevance", color="#9333ea")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("EViSE Multi-Criteria Scores (0-1)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()

    fact = [s.get("factuality_score_pct", 0.0) for s in stages]
    numv = [s.get("number_verified_pct", 0.0) for s in stages]
    entv = [s.get("entity_verified_pct", 0.0) for s in stages]
    axes[1].bar(x - w, fact, w, label="Factuality Score %", color="#059669")
    axes[1].bar(x, numv, w, label="Numbers Verified %", color="#2563eb")
    axes[1].bar(x + w, entv, w, label="Entities Verified %", color="#d97706")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names)
    axes[1].set_ylim(0, 108)
    axes[1].set_title("Factuality & Hallucination Control (%)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()

    plt.tight_layout()
    p5 = os.path.join(charts_dir, "05_evise_and_faithfulness.png")
    plt.savefig(p5, dpi=160)
    plt.close(fig)
    saved.append(p5)
    return saved


def generate_all_charts_and_report(cfg: Optional[PipelineConfigV2] = None) -> Dict[str, Any]:
    cfg = cfg or get_default_config()
    cfg.ensure_dirs()
    charts_dir = cfg.resolve_output_dir(cfg.charts_dir)

    stage_specs = [
        ("baseline", "Base Qwen3-8B"),
        ("sft", "Phase 1 SFT (20k Gold)"),
        ("grpo", "Phase 2 SFT+GRPO"),
    ]
    stages: List[Dict[str, Any]] = []
    for tag, label in stage_specs:
        data = _read_json(cfg.resolve_file(os.path.join(cfg.metrics_dir, f"{tag}_eval.json")))
        if data:
            entry = dict(data)
            entry["label"] = label
            stages.append(entry)

    charts: List[str] = []
    for fn in (_plot_sft_curves, _plot_grpo_curves, _plot_filter_funnel):
        p = fn(cfg, charts_dir)
        if p:
            charts.append(p)
    charts.extend(_plot_stage_comparison(stages, charts_dir))

    # Write CSV summary
    csv_path = cfg.resolve_file(os.path.join(cfg.metrics_dir, "comparison_summary_v2.csv"))
    fields = [
        "label",
        "rouge1_f1",
        "rouge2_f1",
        "rougeL_f1",
        "r155_rouge1_f1",
        "r155_rouge2_f1",
        "r155_rougeL_f1",
        "evise_faithfulness",
        "evise_coherence",
        "evise_relevance",
        "factuality_score_pct",
        "number_verified_pct",
        "entity_verified_pct",
        "copy_4gram_pct",
        "peak_vram_gb",
    ]
    if stages:
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(stages)

    # Write Markdown project report
    filter_stats = _read_json(cfg.resolve_file(os.path.join(cfg.metrics_dir, "filter_stats.json"))) or {}
    report_path = cfg.resolve_file(os.path.join(cfg.metrics_dir, "project_report_v2.md"))
    lines = [
        "# Vietnamese PDF Summarizer v2 — FinePDFs-Edu + Qwen3-32B Distillation + SFT (2 Epochs) + GRPO Online RL",
        "",
        "## 1. Pipeline Overview",
        f"- **Raw Data Source:** `{cfg.finepdfs_repo}` (`{cfg.finepdfs_lang}`, exact single OCR PDF pages via `page_ends`)",
        f"- **Teacher Model:** `{cfg.teacher_model_name}` via vLLM (25,000 raw -> 20,000 gold filtered)",
        f"- **Student Model:** `{cfg.base_model_name}` (BF16 LoRA r={cfg.lora_r}, alpha={cfg.lora_alpha}, label_smoothing={cfg.sft_label_smoothing})",
        f"- **RL Phase 2:** Online GRPO (G={cfg.grpo_num_generations}, beta={cfg.grpo_beta}, lr={cfg.grpo_learning_rate}) with 4-gate reward (EViSE + Numbers + Proper Nouns + Anti-Copy/Style)",
        f"- **OCR Engine:** `{cfg.ocr_model_name}` (250 DPI) + Factuality-Guided Best-of-N Reranking",
        "",
        "## 2. Dataset Filtering Summary",
        f"- Raw Teacher labeled: **{filter_stats.get('raw_input_count', 'N/A')}**",
        f"- Tier-1 Strict passed: **{filter_stats.get('tier1_strict_passed', 'N/A')}**",
        f"- Gold selected: **{filter_stats.get('gold_total', 'N/A')}** (Train: {filter_stats.get('sft_train_count', 'N/A')} / Val: {filter_stats.get('sft_val_count', 'N/A')})",
        f"- Gold EViSE-F: **{filter_stats.get('gold_avg_evise_F', 'N/A')}** | Num Verified: **{filter_stats.get('gold_num_verified_pct', 'N/A')}%**",
        "",
        "## 3. Quantitative Evaluation (Independent PDF OCR Test Set)",
        "",
        "| Stage | Vi-R1 | Vi-R2 | Vi-RL | R155-R1 | EViSE F | EViSE C | EViSE R | Factuality % | Num OK % | Ent OK % | Copy 4g % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in stages:
        lines.append(
            f"| {s['label']} | {s.get('rouge1_f1',0):.2f} | {s.get('rouge2_f1',0):.2f} | {s.get('rougeL_f1',0):.2f} | "
            f"{s.get('r155_rouge1_f1',0):.2f} | {s.get('evise_faithfulness',0):.4f} | {s.get('evise_coherence',0):.4f} | "
            f"{s.get('evise_relevance',0):.4f} | {s.get('factuality_score_pct',0):.2f} | "
            f"{s.get('number_verified_pct',0):.2f} | {s.get('entity_verified_pct',0):.2f} | {s.get('copy_4gram_pct',0):.2f} |"
        )

    lines.extend(["", "## 4. Generated Charts", ""])
    for c in charts:
        lines.append(f"- `{os.path.basename(c)}`")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[OK][REPORT] Generated {len(charts)} charts -> {charts_dir}")
    print(f"[OK][REPORT] Markdown report -> {report_path}")
    return {"charts": charts, "csv": csv_path, "report": report_path}


if __name__ == "__main__":
    generate_all_charts_and_report()
