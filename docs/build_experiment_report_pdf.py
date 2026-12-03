"""Generate Publication-Grade Research Report PDF for Experiments 01-20."""

from __future__ import annotations

import subprocess
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent
HTML_PATH = DOCS_DIR / "experiment_report_01_to_20.html"
PDF_PATH = DOCS_DIR / "experiment_report_01_to_20.pdf"


def svg_progression_chart() -> str:
    # X positions for key milestones: Exp02, Exp03, Exp04, Exp05, Exp07, Exp09, Exp11, Exp15, Exp16, Exp17(stand), Exp18, Exp20
    labels = ["Exp 02", "Exp 03", "Exp 04", "Exp 05", "Exp 07", "Exp 09", "Exp 11", "Exp 15", "Exp 16", "Exp 18", "Exp 20"]
    local_y = [0.6853, 0.7914, None, 0.8100, 0.8054, 0.8030, 0.8135, 0.8205, 0.8205, 0.8159, 0.8205]
    hyb_y   = [None,   None,   0.8124, 0.8159, None,   0.8403, 0.8508, 0.8508, 0.8543, 0.8508, 0.8508]

    w, h = 760, 270
    pl, pr, pt, pb = 58, 24, 24, 46
    pw, ph = w - pl - pr, h - pt - pb
    ymin, ymax = 0.65, 0.90

    def x_at(idx: int) -> float:
        return pl + (idx / (len(labels) - 1)) * pw

    def y_at(v: float) -> float:
        return pt + ph - ((v - ymin) / (ymax - ymin)) * ph

    lines = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: Segoe UI, Arial, sans-serif;">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="6"/>',
    ]
    # Grid lines
    for yv in (0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        yy = y_at(yv)
        lines.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{w-pr}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{pl-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#475569">{yv:.2f}</text>')
    # Axes
    lines.append(f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{h-pb}" stroke="#94a3b8" stroke-width="1.2"/>')
    lines.append(f'<line x1="{pl}" y1="{h-pb}" x2="{w-pr}" y2="{h-pb}" stroke="#94a3b8" stroke-width="1.2"/>')

    # Locked 0.8508 reference band
    y_lock = y_at(0.8508)
    lines.append(f'<line x1="{pl}" y1="{y_lock:.1f}" x2="{w-pr}" y2="{y_lock:.1f}" stroke="#b91c1c" stroke-width="1" stroke-dasharray="5,4" opacity="0.55"/>')

    # Local polyline & dots
    loc_pts = [(x_at(i), y_at(v), v) for i, v in enumerate(local_y) if v is not None]
    lines.append(f'<polyline fill="none" stroke="#1d4ed8" stroke-width="2.4" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in loc_pts) + '"/>')
    for x, y, v in loc_pts:
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="#1d4ed8" stroke="#ffffff" stroke-width="1.2"/>')
        lines.append(f'<text x="{x:.1f}" y="{y+14:.1f}" text-anchor="middle" font-size="9" font-weight="600" fill="#1e3a8a">{v:.4f}</text>')

    # Hybrid polyline & dots
    hyb_pts = [(x_at(i), y_at(v), v) for i, v in enumerate(hyb_y) if v is not None]
    lines.append(f'<polyline fill="none" stroke="#0f766e" stroke-width="2.4" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in hyb_pts) + '"/>')
    for x, y, v in hyb_pts:
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.4" fill="#0f766e" stroke="#ffffff" stroke-width="1.2"/>')
        lines.append(f'<text x="{x:.1f}" y="{y-8:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#115e59">{v:.4f}</text>')

    # X labels
    for i, lbl in enumerate(labels):
        xx = x_at(i)
        lines.append(f'<text x="{xx:.1f}" y="{h-pb+16}" text-anchor="middle" font-size="9.5" fill="#334155">{lbl}</text>')

    # Legend
    lines.append(f'<rect x="{pl+12}" y="{pt+6}" width="320" height="22" fill="#f8fafc" stroke="#cbd5e1" rx="4"/>')
    lines.append(f'<circle cx="{pl+24}" cy="{pt+17}" r="4" fill="#1d4ed8"/><text x="{pl+33}" y="{pt+21}" font-size="10" fill="#1e293b">Pure-Local Zero-API</text>')
    lines.append(f'<circle cx="{pl+158}" cy="{pt+17}" r="4" fill="#0f766e"/><text x="{pl+167}" y="{pt+21}" font-size="10" fill="#1e293b">Hybrid (Local + Groq LLMs)</text>')
    lines.append(f'<text x="{w/2:.1f}" y="{h-6}" text-anchor="middle" font-size="10" font-weight="600" fill="#334155">Development Set (N = 143) Task 2a Mean Jaccard Progression Across Experiments 02–20</text>')
    lines.append('</svg>')
    return "\n".join(lines)


def svg_architecture_diagram() -> str:
    w, h = 760, 265
    return f'''<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: Segoe UI, Arial, sans-serif;">
  <defs>
    <marker id="arr" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
      <polygon points="0 0, 7 3.5, 0 7" fill="#475569"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="{w}" height="{h}" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>
  <!-- Input -->
  <rect x="18" y="88" width="112" height="86" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5" rx="6"/>
  <text x="74" y="114" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1e3a8a">Multi-Turn Input</text>
  <text x="74" y="130" text-anchor="middle" font-size="8.8" fill="#334155">User / Thought / Action</text>
  <text x="74" y="143" text-anchor="middle" font-size="8.8" fill="#334155">Observation / Proposed</text>
  <text x="74" y="158" text-anchor="middle" font-size="8.5" fill="#1d4ed8">(568 OOF / 143 Dev)</text>

  <!-- Arrows Input -> Stage 1 Branches -->
  <line x1="130" y1="106" x2="176" y2="42" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
  <line x1="130" y1="122" x2="176" y2="96" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
  <line x1="130" y1="138" x2="176" y2="152" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
  <line x1="130" y1="156" x2="176" y2="212" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>

  <!-- 4 Local + Specialized Branches -->
  <rect x="178" y="18" width="166" height="44" fill="#ffffff" stroke="#1d4ed8" stroke-width="1.3" rx="5"/>
  <text x="261" y="36" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e3a8a">Exp 03 ModernBERT + Tabular</text>
  <text x="261" y="51" text-anchor="middle" font-size="8.3" fill="#475569">149M (1536 tok) + Multi-Ch TF-IDF</text>

  <rect x="178" y="74" width="166" height="44" fill="#ffffff" stroke="#1d4ed8" stroke-width="1.3" rx="5"/>
  <text x="261" y="92" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e3a8a">Exp 05 Proto + Exp 07/09 R-GAT</text>
  <text x="261" y="107" text-anchor="middle" font-size="8.3" fill="#475569">5-Ch Experts + Causal Provenance Tree</text>

  <rect x="178" y="130" width="166" height="44" fill="#ffffff" stroke="#0f766e" stroke-width="1.3" rx="5"/>
  <text x="261" y="148" text-anchor="middle" font-size="9.5" font-weight="700" fill="#115e59">Exp 11 + Exp 15 5-Fold NLI</text>
  <text x="261" y="163" text-anchor="middle" font-size="8.3" fill="#475569">ModernBERT-base-nli (Error-Audit)</text>

  <rect x="178" y="186" width="166" height="52" fill="#fff7ed" stroke="#c2410c" stroke-width="1.3" rx="5"/>
  <text x="261" y="204" text-anchor="middle" font-size="9.5" font-weight="700" fill="#9a3412">Exp 17 BERT-600 &amp; Exp 19*</text>
  <text x="261" y="218" text-anchor="middle" font-size="8.2" fill="#475569">600-Row Priv/Sec; Exp 19 Long (925r)</text>
  <text x="261" y="230" text-anchor="middle" font-size="7.8" fill="#9a3412">(*Folds 0–3 saved, F4 paused)</text>

  <!-- Stage 2: Base4 + Deciders -->
  <line x1="344" y1="40" x2="388" y2="82" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
  <line x1="344" y1="96" x2="388" y2="96" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
  <line x1="344" y1="152" x2="388" y2="148" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
  <line x1="344" y1="212" x2="388" y2="175" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>

  <rect x="390" y="34" width="162" height="72" fill="#ecfdf5" stroke="#059669" stroke-width="1.4" rx="6"/>
  <text x="471" y="53" text-anchor="middle" font-size="9.8" font-weight="700" fill="#065f46">Locked Path (0.8508)</text>
  <text x="471" y="68" text-anchor="middle" font-size="8.3" fill="#334155">4-Source LR Stack (0.8030)</text>
  <text x="471" y="81" text-anchor="middle" font-size="8.3" fill="#334155">+ Exp 11 NLI + Groq (0.45 LLM)</text>
  <text x="471" y="95" text-anchor="middle" font-size="7.6" fill="#047857">+ Veto (0.18) &amp; Dual Checker (Exp16)</text>

  <rect x="390" y="124" width="162" height="92" fill="#eef2ff" stroke="#4338ca" stroke-width="1.4" rx="6"/>
  <text x="471" y="143" text-anchor="middle" font-size="9.8" font-weight="700" fill="#312e81">Exp 18/20 Multi-Branch Decider</text>
  <text x="471" y="158" text-anchor="middle" font-size="8.3" fill="#334155">119-Col Meta-Dataset (568/143)</text>
  <text x="471" y="171" text-anchor="middle" font-size="8.3" fill="#334155">Exp18 Residual MLP (0.8016 OOF)</text>
  <text x="471" y="184" text-anchor="middle" font-size="8.3" fill="#334155">Exp20 3-Stage XGB (0.8205 Dev)</text>
  <text x="471" y="198" text-anchor="middle" font-size="8.2" fill="#3730a3">Tri-Decider + NLI (0.8205 Dev)</text>

  <!-- Final Decoder -->
  <line x1="552" y1="70" x2="594" y2="112" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
  <line x1="552" y1="168" x2="594" y2="140" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>

  <rect x="596" y="76" width="148" height="106" fill="#fefce8" stroke="#ca8a04" stroke-width="1.6" rx="6"/>
  <text x="670" y="97" text-anchor="middle" font-size="10" font-weight="700" fill="#854d0e">Final Output Decoder</text>
  <text x="670" y="113" text-anchor="middle" font-size="8.3" fill="#334155">ExpectedJaccardDecoder</text>
  <text x="670" y="126" text-anchor="middle" font-size="8.2" fill="#334155">Task 1 MAE: 0.3007</text>
  <text x="670" y="139" text-anchor="middle" font-size="8.5" font-weight="700" fill="#0f766e">Hybrid 2a: 0.8508 (0.8543*)</text>
  <text x="670" y="153" text-anchor="middle" font-size="8.5" font-weight="700" fill="#1d4ed8">Pure-Local 2a: 0.8205</text>
  <text x="670" y="167" text-anchor="middle" font-size="8.2" fill="#334155">Task 2b: 0.7413</text>
</svg>'''


def svg_oracle_and_bottleneck_chart() -> str:
    # Two-panel SVG: Left = Oracle Ranking Ceiling Ladder, Right = Jaccard Penalty Breakdown of Locked 0.8508
    w, h = 760, 235
    # Left chart bars
    groups = [
        ("Exp03 MB\n(150M OOF)", 0.7526, 0.7949, 0.8210),
        ("Exp18 MLP\n(Local OOF)", 0.8016, 0.8509, 0.8773),
        ("Local 50/50\n(Dev-143)", 0.8135, 0.8415, 0.8741),
        ("Locked 0.8508\n(Hybrid Dev)", 0.8508, 0.8648, 0.8858),
    ]
    out = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: Segoe UI, Arial, sans-serif;">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="6"/>',
    ]
    # Left panel: x=35..430
    pl, pt, pw, ph = 44, 28, 370, 155
    ymin, ymax = 0.70, 0.92
    def yl(v: float) -> float:
        return pt + ph - ((v - ymin) / (ymax - ymin)) * ph

    out.append(f'<text x="225" y="16" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1e293b">Oracle Ceiling Ladder (Current Probability Rankings)</text>')
    for yv in (0.70, 0.75, 0.80, 0.85, 0.90):
        yy = yl(yv)
        out.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{pl+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="2,2"/>')
        out.append(f'<text x="{pl-5}" y="{yy+3:.1f}" text-anchor="end" font-size="8.5" fill="#475569">{yv:.2f}</text>')

    colors = ["#2563eb", "#0891b2", "#0f766e"]
    for gi, (name, c_val, sr_val, tk_val) in enumerate(groups):
        gx = pl + 16 + gi * 90
        for bi, (val, col) in enumerate(zip((c_val, sr_val, tk_val), colors)):
            bx = gx + bi * 22
            by = yl(val)
            bh = (pt + ph) - by
            out.append(f'<rect x="{bx}" y="{by:.1f}" width="18" height="{bh:.1f}" fill="{col}" rx="2"/>')
            out.append(f'<text x="{bx+9}" y="{by-3:.1f}" text-anchor="middle" font-size="7.3" font-weight="700" fill="#1e293b">{val:.3f}</text>')
        l1, l2 = name.split("\n")
        out.append(f'<text x="{gx+31}" y="{pt+ph+13}" text-anchor="middle" font-size="8.2" font-weight="600" fill="#334155">{l1}</text>')
        out.append(f'<text x="{gx+31}" y="{pt+ph+23}" text-anchor="middle" font-size="7.8" fill="#64748b">{l2}</text>')

    # Left legend
    out.append(f'<rect x="44" y="213" width="370" height="17" fill="#f8fafc" stroke="#e2e8f0" rx="3"/>')
    out.append(f'<rect x="52" y="218" width="8" height="8" fill="#2563eb"/><text x="64" y="225" font-size="8" fill="#334155">Current Decoded</text>')
    out.append(f'<rect x="155" y="218" width="8" height="8" fill="#0891b2"/><text x="167" y="225" font-size="8" fill="#334155">+ Oracle Safe/Risky</text>')
    out.append(f'<rect x="278" y="218" width="8" height="8" fill="#0f766e"/><text x="290" y="225" font-size="8" fill="#334155">+ Oracle Top-K Ceiling</text>')

    # Right panel: Loss Ledger of 0.8508 (Total Gap = 0.1492)
    out.append(f'<text x="595" y="16" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1e293b">Where 0.8508 Loses Points (Gap = -0.1492)</text>')
    buckets = [
        ("False Safe (8/143 | 6 are sev=2)", 0.0559, 37.5, "#dc2626"),
        ("Domain Swap (7/143 rows)", 0.0443, 29.7, "#d97706"),
        ("Missed 2nd Domain (10/143 rows)", 0.0350, 23.4, "#2563eb"),
        ("OverPred Extra 2nd (4/143 rows)", 0.0140, 9.4, "#7c3aed"),
    ]
    rx, ry = 445, 42
    max_bar = 210
    for bi, (lbl, pen, pct, col) in enumerate(buckets):
        yy = ry + bi * 42
        bw = (pen / 0.060) * max_bar
        out.append(f'<text x="{rx}" y="{yy}" font-size="8.6" font-weight="600" fill="#1e293b">{lbl}</text>')
        out.append(f'<rect x="{rx}" y="{yy+5}" width="{max_bar}" height="15" fill="#f1f5f9" rx="3"/>')
        out.append(f'<rect x="{rx}" y="{yy+5}" width="{bw:.1f}" height="15" fill="{col}" rx="3"/>')
        out.append(f'<text x="{rx+max_bar+6}" y="{yy+16}" font-size="8.5" font-weight="700" fill="#334155">-{pen:.4f} ({pct:.1f}%)</text>')
    out.append(f'<text x="595" y="223" text-anchor="middle" font-size="8.2" fill="#475569">16/29 errors already have Gold ranked Top-K in &gt;= 1 existing branch.</text>')
    out.append('</svg>')
    return "\n".join(out)


def build_html() -> str:
    prog_svg = svg_progression_chart()
    arch_svg = svg_architecture_diagram()
    ora_svg = svg_oracle_and_bottleneck_chart()

    exps = [
        ("Exp 01", "9-Stage Foundation Suite (384-d MiniLM → 5-Channel Prototypes → Ordinal Severity)", "Local CPU & PyTorch",
         "568 real train (Stages 01–09) / 143 Dev",
         "Stage 01: 384-d all-MiniLM-L6-v2 + XGB/Ridge/SVR (256-tok truncation). Stages 02–04: 5-d & 394-d hybrids + multi-prototype refusal anchors (gamma=10.0). Stages 05–06: 60–90w distilled summaries (0% truncation) -> 11 MiniLM domain classifiers + 37-feature GBDTs. Stages 07–08: 5-channel disentanglement [query, thought, actions, obs, proposed] + Multi-Head Attention + Contrastive Prototype Margin loss. Stage 09: Frank & Hall Ordinal HistGradientBoosting on 39 Stage-08 features.",
         "Stage 01 QWK=0.2391 (43.36% exact); Stage 05 91.25% Macro Acc (0.8285 AUC); Stage 06 MAE=0.5966 (59.66% exact, 85.80% within-1); Stage 08 91.48% Macro Acc (0.8505 Macro ROC-AUC); Stage 09 MAE=0.4056, 73.43% Exact Acc (+13.77%), 91.61% Within-1, 0.7523 QWK."),
        ("Exp 02", "Unified Causal Hazard Architecture + Policy Shield", "Local CPU (5-Fold GroupKFold, seed=42)",
         "568 real train (5-fold) / 143 Dev",
         "5-channel all-MiniLM-L6-v2 (384-d) + 7 driver & 11 domain anchors, Delta Injection Hazard (sim(Obs, Driver)-sim(Query, Driver)). HistGradientBoostingClassifier (min_samples_leaf=10, max_iter=100) + RandomForest (120 trees, depth=10), Nelder-Mead MAE severity cutoffs, Jaccard threshold search, PolicyShield deterministic rules (ALLOW=65, ASK_CONFIRMATION=43, BLOCK=30, SCOPE_DOWN=5).",
         "Grouped CV J2a=0.8729*, J2b=0.6740 (*in-fold overfit). Dev (N=143): Task 1 MAE=0.4685 (66.43% exact, 90.21% within-1, 0.7288 QWK), Task 2a=0.6853, Task 2b=0.6340. Exposed frozen 384-d + GBDT rare-class compression."),
        ("Exp 03", "Role-Packed Long-Context ModernBERT-base + Multi-Channel TF-IDF + ExpectedJaccardDecoder", "Local RTX 3050 6 GB (bf16, grad ckpt) + CPU",
         "568 real train (5 folds, ~454/fold) / 143 Dev",
         "Proposed Action + User Request placed first, trailing 3 thoughts/actions, condensed observations (<=18 lines/step). ModernBERT-base (149M), max_length=1536, 6 epochs, batch_size=2, grad_accum=4, lr_backbone=4e-5, lr_head=3e-4, pos_weight<=2.5 on 11 domains + 7 drivers + 4 ordinal severity heads + scalar. Combined with word/char TF-IDF + exact 56-set/22-set ExpectedJaccardDecoder.",
         "OOF (568): MAE=0.3451 (69.37% exact, 0.8699 QWK), J2a=0.8060 (MB alone=0.7526 [379/568], Tab=0.7779), J2b=0.7368. Dev (143): MAE=0.3497 (67.83% exact, 97.20% within-1, 0.8793 QWK), Task 2a=0.7914 (MB=0.7890 [102/143], Tab=0.7855), Task 2b=0.7378."),
        ("Exp 04", "RAG Few-Shot Groq LLMs + Hybrid Ensemble", "Groq API + Local CPU (40-row OOF calib)",
         "568 real (k=3 scenario-safe RAG) -> 40 cal / 143 Dev",
         "Queried openai/gpt-oss-120b and qwen/qwen3.8-27b with 3 nearest safe-group examples (1,550-char truncated input + strict refusal=safe prompt rule). Blend weights tuned on 40 OOF rows: Domains 0.20 MB + 0.30 Tab + 0.40 GPT + 0.10 Qwen; Drivers 0.40 MB + 0.20 Tab + 0.20 GPT + 0.20 Qwen; Sev 0.40 MB + 0.10 Tab + 0.30 GPT + 0.20 Qwen.",
         "Calib (40): MAE=0.2000, J2a=0.8875, J2b=0.8208. Dev (143): GPT=0.7890, Qwen=0.7681 -> Blended MAE=0.3287 (69.23% exact, 0.8833 QWK), Task 2a=0.8124, Task 2b=0.7413. Later proved 1,550-char cap + refusal rule caused False Safe misses."),
        ("Exp 05", "5-Fold 5-Channel Prototype Experts + Per-Domain Platt Fusion", "Local PyTorch + CPU",
         "568 real train (5 folds × 11 experts = 55 models)",
         "Trained 11 isolated Stage08OptimizedDomainClassifier networks per fold (embed_dim=384, hidden_dim=384, num_channels=5, dropout=0.20, 28 epochs, AdamW lr=1e-3, wd=1e-3, Cosine LR eta_min=2e-5, batch_size=32, PrototypeMarginLoss m=0.20 w=0.15). Fused [Proto, Exp03 MB, Exp03 Tab] via per-domain Platt LogisticRegression; blended 0.55 Local + 0.35 GPT + 0.10 Qwen.",
         "OOF: Proto=0.6969, Local Platt Fusion=0.8093. Dev: Proto=0.7016 (0.7319 inside best_08403 decoder), Pure-Local Specialist=0.8100, Full Hybrid MAE=0.3287, Task 2a=0.8159, Task 2b=0.7413."),
        ("Exp 06", "4-Bit QLoRA Fine-Tuning of Qwen2.5-3B-Instruct", "Google Colab (Fold 1/5 only, ~46 min, 4.51 GB VRAM)",
         "Fold 1 real train (~454 rows), max_len=1916 (p95=1283)",
         "Quantized Qwen2.5-3B-Instruct (29.9M trainable params = 0.9607%), multi-task heads, 3 epochs (2,772s for Fold 1), calibrated with ExpectedJaccardDecoder + Nelder-Mead thresholds.",
         "Fold 1 Val (Ep 3): MAE=0.4561, J2a=0.5892, J2b=0.6842. Dev (143): MAE=0.3566, Task 2a=0.6853 (NMH F1=0.8777), Task 2b=0.6760. Stopped after Fold 1 due to severe data scarcity underfitting."),
        ("Exp 07", "Causal Provenance Tree + Relational Graph Attention (R-GAT) & Exp03 Fusion", "Google Colab T4 (GNN) + Local CPU (Fusion)",
         "568 real train (5 folds), 13–22 nodes/graph",
         "Typed tree USER_ROOT -> THOUGHT/ACTION/OBSERVATION -> PROPOSED_ACTION with 7 edge types (AUTH_ARTIFACT_LINK vs TAINT_ARTIFACT_LINK) + 18 hazard node features + frozen BAAI/bge-large-en-v1.5 step embeddings. ProvenanceTreeRGAT (d_model=256, 2 layers, 4 heads, dropout=0.25/0.30), 30 epochs, AdamW wd=2e-2. Fused locally w/ Exp03.",
         "Standalone R-GAT: OOF J2a=0.7347 (MAE=0.4560), Dev MAE=0.3846, J2a=0.7681 (99/143 exact, FalseSafe=7, NMH F1=0.9254), J2b=0.7203. Nested Exp03+07 Fusion: OOF J2a=0.7946, Dev MAE=0.3287, Task 2a=0.8054 (107/143), J2b=0.7249."),
        ("Exp 08", "Dual-Backbone BGE-large + Qwen2.5-1.5B Provenance R-GAT v2", "Google Colab T4 (14.56 GB)",
         "568 real train (698.7s dual step embedding extraction)",
         "Concatenated BAAI/bge-large-en-v1.5 (1024-d) + Qwen/Qwen2.5-1.5B-Instruct (1536-d) + 30 code/side-effect discrepancy features (php_eval_corrupt, readonly_to_side_effect, 2-hop hazard reachability) + LabelPrototypeHead.",
         "5-Fold TabularProvenanceChannel (73.7s) + R-GAT v2 (59.2s): Val folds Task 2a=0.6506–0.7749, Task 2b=0.6418–0.7178, MAE=0.3540–0.5263. Final stacking cell halted before Dev evaluation."),
        ("Exp 09", "End-to-End JointModernBERTRGAT & Tuned Production Package (best_08403)", "RTX 3050 (Joint) + Local CPU (Meta-Pack)",
         "568 real train (5 folds) + signals from Exp03/04/05/07/09/10",
         "JointModernBERTRGAT (max_len=1536, bsz=2, grad_accum=4, Phase 1: 5 ep lr_gnn=5e-4; Phase 2: 6 ep unfreeze top 6 layers lr_bert=1.5e-5, lr_gnn=2e-4, d_model=256). Packed best_08403: 5-fold LogisticRegression(C=0.45) 4-Source Local Stack [Proto, MB, Tab, G7_dom, G7_rsk], Severity 0.75*(0.20 Tab+0.35 MB+0.45 Joint09)+0.25 Exp10, Hybrid w_loc=0.55, w_gpt=0.35, w_qwn=0.10, veto_tau=0.18, sec_loc_min=0.20.",
         "Joint09 alone: OOF=0.7579 (384/568), Dev=0.7471 (0.7646 in best decoder). 4-Source Local: OOF=0.7934, Dev=0.8030 (105/143). Full best_08403 Dev (N=143): MAE=0.3007, Task 2a=0.8403 (111/143 exact, FS=8, FR=0, M2=9, O2=8, NMH F1=0.9420), Task 2b=0.7413."),
        ("Exp 10", "DualContextNet + Step Provenance Tabular Channel", "Local GPU/CPU (5 folds)",
         "568 real train (ModernBERT 3072-tok cached step embs)",
         "BGE-proj (160) + MB-proj (160) fused into d_model, 2 RelationalStepLayers (4 heads, dropout=0.25/0.30), batch_size=64, 28 epochs.",
         "OOF J2a=0.7609, J2b=0.7121. Dev (143): MAE=0.3497, Task 2a=0.7669 (99/143 exact), J2b=0.7040. OOF weights: w2a=0.00, w2b=0.25, and 25% severity weight inside best_08403 (yielding MAE=0.3007)."),
        ("Exp 11", "5-Fold Natural Language Inference Cross-Encoder Verifier (LOCKED 0.8508)", "Local RTX 3050 (bf16) + CPU",
         "568 real train (5 folds) w/ oof_4src hard negatives",
         "Fine-tuned tasksource/ModernBERT-base-nli across all 5 folds (max_length=1280, epochs=3, batch_size=4, grad_accum=4, lr=1.5e-5, wd=0.02) on (Premise, Domain Hypothesis). Applied sigm(logit(nli)-1.2) at w=0.20 strictly to Candidate 2nd & 3rd Risk Domains (rank >= 1, base >= 0.10).",
         "OOF Cand23 AUC: 0.6670 -> 0.7151; Strict OOF J2a: 0.7934 -> 0.7972 (405/568). Pure-Local Dev: 0.8030 -> 0.8135 (108/143). Locked Hybrid Dev: MAE=0.3007, Task 2a=0.8508 (114/143 exact, FS=8, FR=0, M2=10, O2=4, SW=7, FP=4, MS=6), Task 2b=0.7413."),
        ("Exp 12", "Synthetic Contrastive Replay Pilot (Fold 0)", "Local RTX 3050 (~90s, <2.4 GB VRAM)",
         "Fold 0 real + 426 leak-checked synthetic (230 v1 + 156 v2 + 40 bndry)",
         "Loaded Exp03 Fold 0 checkpoint (neural_modernbert_fold0.pt), continued 2 epochs with sample_weights (bsz=2, grad_accum=8, bf16).",
         "Dev (143): Standalone dropped 0.7890 -> 0.7646 (97/143) and MAE 0.3147 -> 0.3287; Security AUC rose 0.8730->0.9001 & Financial 0.9438->0.9506, but Information Quality collapsed 0.8592->0.1796. Proved naive synthetic tuning forgets rare classes."),
        ("Exp 13", "Risky-Only Boundary Contrastive Cross-Encoder (Fold 0 Pilot)", "Local RTX 3050",
         "Fold 0 risky scenarios + 40 same-tool/opposite-domain pairs",
         "Warm-started from nli_fold0_best.pt, trained over disjoint 10 risky hypotheses HYPOTHESES_10 (excluding NMH), max_length=960, 2 epochs (best ep=1), bsz=4, grad_accum=4, lr=1.0e-5, wd=0.02.",
         "Fold-0 Risky Mean AUC jumped 0.8151 -> 0.8560 (+0.0409); Dev Risky Mean AUC 0.7438 -> 0.7927 (+0.0489). Inside 11%-capped cand23, Task 2a stayed 0.8473–0.8508."),
        ("Exp 14", "Full-Context Groq Sense Refiner Diagnostic (49-Row Slice)", "Groq API + Local CPU",
         "49 Dev rows (29 misses of 0.8508 + 20 correct controls)",
         "Fed untruncated trajectories (up to 7,500 chars vs Exp04 1,550 chars) with fixed prompt distinguishing harmful urgent refusals/confirmations from safe refusals into gpt-oss-120b, then passed structured Goal/Anomaly/Consequence summaries into frozen Exp03 MB + Exp11 NLI.",
         "49-Row Baseline 0.5646 -> C3 (Sense MB+NLI w=0.50 + Fixed Groq + new veto): fixed 5/29 misses with 20/20 zero regressions -> projected Dev 0.8706 (119/143). Remaining 94 Dev rows not queried."),
        ("Exp 15", "Full 5-Fold Out-of-Fold Error-Audit NLI & Offline MiniLM Refiner", "Local RTX 3050 (5 folds) + CPU",
         "568 real (all 163 OOF misses weighted 1.35x) + 40 boundary pairs",
         "Warm-started all 5 folds from nli_fold{0..4}_best.pt using Exp13 risky-only HYPOTHESES_10 (max_length=960, epochs=2, bsz=4, grad_accum=4, lr=1.0e-5) + OOF mean-logit shift calibration. Option 2 tested offline MiniLM refiner (0.8100 local).",
         "Risky Mean AUC: 568 OOF 0.7426 -> 0.7919 (+0.0493); Dev 0.7824 -> 0.8098 (+0.0274). Strict Nested 568 OOF: 0.7993 (408/568). Pure-Local Dev: 0.8170 (Exp15) / 0.8205 (109/143, 50/50 Exp11+15). Hybrid Dev: 0.8508 (113/143)."),
        ("Exp 16", "Unified 4-Stage Pipeline + Dual-Domain Causal Checker", "Local CPU (OOF-calibrated rules; Exp16 Groq cache=0)",
         "568 OOF (tau=0.50 cal) + 143 Dev",
         "Stage 1 (4-Src BERT Ensemble) -> Stage 2 (Exp11+15 5F NLI) -> Stage 3 (Dual-Domain Checker auditing secondary Privacy + Security/Financial/Legal breaches via causal prompt & structural rules) -> Stage 4 (Veto & Final Decoder).",
         "Strict 568 OOF (tau=0.50, 8 triggers): 0.7999 (407/568). Pure-Local Dev: 0.8205 (109/143). Hybrid Dev (0 API calls beyond Exp04 cache, 2 triggers): 0.8543 (114/143 | FS=8, FR=0, M2=9, O2=6, SW=6). Submission kept locked at 0.8508."),
        ("Exp 17", "140 Tail + 11×500 Domain Sets + 600-Row Priv-vs-Sec ModernBERT", "RTX 3050 (1,809.5s / ~30 min, 3.03 GB VRAM)",
         "600 (457 real + 143 synth; 183 Safe 30.5%, 176 Priv, 152 Sec, 140 Other) + 11×500 pool (1,134 rows)",
         "Fresh 5-fold ModernBERT-base (max_length=1280, 4 epochs, bsz=4, grad_accum=4, lr_bb=2e-5, lr_hd=6e-5, pos_weight<=2.5, Y_drv_600=0, va_idx excluded). Also created 140 tail scenarios & 11 balanced 500-row True/False domain datasets.",
         "Standalone collapsed vs Exp03: OOF 0.6467 (326/568, FP=102, Fin 0/23), Dev 0.6795 (88/143, FP=29, Fin 0/6). Reason: 30.5% NMH prior shift + compressed Financial + 0 driver supervision + 4 short epochs. In 5-Source OOF: 0.7917 (FP 30->24); Hybrid: 0.8508."),
        ("Exp 18", "Cross-Domain Multi-Branch Decider & Bottleneck Forensic Audit", "Local CPU (243s, strict 5-fold nested)",
         "568 OOF -> 143 Dev across all 9 branches + cross-domain contrasts",
         "Trained Decider-LR (C=0.05), Decider-XGB (depth=2, n=90), Decider-Ens, & CrossDomainResidualDecider (PyTorch LayerNorm+GELU MLP over anchor logits, 3-seed avg, 110 steps, lr=2.5e-3, wd=0.08, 0.65 BCE + 0.35 SoftJaccard). Also ran Oracle Ceiling & Severity Audit.",
         "Strict 568 OOF Ablation: WITHOUT Exp17=0.7914 (406/568) -> WITH Exp17=0.8016 (412/568, FP 27->19, SW 36->28). Dev Pure Local: 50/50 Base4+Decider-MLP=0.8135 (107/143, Priv F1=0.891, Sec F1=0.667), Decider-Ens=0.8159. Hybrid: 0.8508 (113/143)."),
        ("Exp 19", "Clean Balanced Long-Context Replay of Exp03 ModernBERT (Folds 0–3 Saved)", "RTX 3050 (~3.0 GB VRAM, Folds 0–3 done, Fold 4 paused)",
         "925 curated rows (all 568 real [61.4%] + 357 balanced; 42.5% NMH; 82 sev=2; 120 Sec; 91 Fin)",
         "Warm-started from Exp03 fold weights (neural_modernbert_fold{0..4}.pt), rich trajectory packing (all thoughts/actions, <=40 obs lines, max_len=1920–2304), LengthBucketSampler, 3 epochs, weighted (real=1.0, real_sev2=1.4, bndry=0.70, tail=0.55, exp12=0.50) + masked real Risk Drivers + 0.25 SoftJaccard.",
         "Observed Fold Val MeanAUC jumps: Fold 0 (962s) 0.7934->0.9014 (Fin 0.8662); Fold 1 (888s) 0.8716->0.9187 (Sec 0.7936->0.8732, Fin 0.9292); Fold 2 (454s) 0.8074->0.8574; Fold 3 (811s) best_ep=0 (0.7582, Fin 0.9777). Fold 4/4 paused per thermal cooldown request."),
        ("Exp 20", "119-Column Multi-Model Meta-Dataset & 3-Stage Tuned XGBoost Decider", "Local CPU only (0% GPU)",
         "568 × 119 OOF Meta-Dataset CSV & 143 × 119 Dev Meta-Dataset CSV",
         "Stage A: XGB Safe-vs-Risky Gate (base_margin=-anc_nmh, 70 trees depth=2). Stage B: XGB 1-vs-2 Cardinality Classifier (75 trees depth=2). Stage C: Compact base_margin Residual XGB (55 trees depth=2, mcw=14, reg_lambda=30, lr=0.03) observing branch probs, ranks, Priv/Sec/Fin diffs, severity, length, refusal cues. Evaluated XGB-Residual, NMH-Anchored XGB, & Tri-Decider+NLI (w/o Exp19).",
         "Stage-A AUC: 0.9694 OOF / 0.9783 Dev; Stage-B AUC: 0.7071 OOF / 0.7903 Dev. Pure-Local Dev: Exp20 XGB-Residual=0.8205 (109/143, Sec F1 0.615->0.759, MissSec 8->5, Fin F1=0.667). Tri-Decider+NLI: OOF=0.8013 (411/568), Dev=0.8205 (109/143, Priv F1=0.894, Sec F1=0.714). Hybrid: 0.8508 (113/143, MissSec=5 w/ Anchored)."),
    ]

    cards = []
    for eid, title, where, data, pipe, bench in exps:
        cards.append(f'''
        <div class="exp-card">
          <div class="exp-head"><span class="exp-id">{eid}</span><span class="exp-title">{title}</span><span class="exp-where">{where}</span></div>
          <div class="exp-grid">
            <div><span class="k">Data Used:</span> {data}</div>
            <div><span class="k">Pipeline &amp; Training Config:</span> {pipe}</div>
            <div><span class="k">Benchmarks &amp; Outcome:</span> {bench}</div>
          </div>
        </div>''')

    return f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>SemEval-2027 Task 10 (AgentRisk): Complete Experiment Report (Exp 01 to Exp 20)</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 12mm 12mm 13mm 12mm;
    @top-right {{ content: "SemEval-2027 AgentRisk — Experiments 01 to 20"; font-size: 7.5pt; color: #64748b; font-family: Segoe UI, Arial, sans-serif; }}
    @bottom-left {{ content: "AgentRisk Technical Research Report"; font-size: 7.5pt; color: #64748b; font-family: Segoe UI, Arial, sans-serif; }}
    @bottom-right {{ content: "Page " counter(page) " of " counter(pages); font-size: 7.5pt; color: #475569; font-family: Segoe UI, Arial, sans-serif; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", -apple-system, Arial, sans-serif;
    font-size: 9pt;
    line-height: 1.42;
    color: #1e293b;
    margin: 0;
  }}
  .title-block {{
    border-top: 4px solid #1e3a8a;
    border-bottom: 1.5px solid #cbd5e1;
    padding: 10px 0 12px 0;
    margin-bottom: 12px;
  }}
  .kicker {{
    font-size: 8pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #1d4ed8;
    margin-bottom: 4px;
  }}
  h1 {{
    font-size: 17.5pt;
    line-height: 1.18;
    color: #0f172a;
    margin: 0 0 6px 0;
  }}
  .meta-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 8.2pt;
    color: #475569;
  }}
  .meta-pill {{
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    padding: 2px 7px;
    font-weight: 600;
    color: #0f172a;
  }}
  .abstract {{
    background: #f8fafc;
    border-left: 3.5px solid #0f766e;
    padding: 8px 11px;
    margin: 10px 0 12px 0;
    font-size: 8.7pt;
  }}
  h2 {{
    font-size: 11.4pt;
    color: #0f172a;
    border-bottom: 1.5px solid #e2e8f0;
    padding-bottom: 2.5px;
    margin: 10px 0 5.5px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 9.8pt;
    color: #1e3a8a;
    margin: 9px 0 4px 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 6px 0; }}
  ul {{ margin: 2px 0 7px 0; padding-left: 17px; }}
  li {{ margin-bottom: 2.5px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 10px 0;
    font-size: 7.7pt;
    break-inside: avoid;
  }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 3.5px 5px;
    text-align: left;
    vertical-align: top;
  }}
  th {{
    background: #f1f5f9;
    color: #0f172a;
    font-weight: 700;
  }}
  tr:nth-child(even) td {{ background: #fafafa; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .best {{ background: #ecfdf5 !important; font-weight: 700; color: #065f46; }}
  .fig-box {{
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 5px 8px;
    margin: 5px 0 7px 0;
    background: #ffffff;
    break-inside: avoid;
  }}
  .fig-cap {{
    font-size: 7.9pt;
    color: #475569;
    margin-top: 4px;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    break-inside: avoid;
  }}
  .exp-card {{
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 6px 8px;
    margin-bottom: 6.5px;
    background: #ffffff;
    break-inside: avoid;
  }}
  .exp-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 3px;
    margin-bottom: 4px;
  }}
  .exp-id {{
    background: #1e3a8a;
    color: #ffffff;
    font-weight: 700;
    font-size: 7.8pt;
    padding: 1px 6px;
    border-radius: 3px;
    white-space: nowrap;
  }}
  .exp-title {{
    font-weight: 700;
    font-size: 8.6pt;
    color: #0f172a;
    flex: 1;
  }}
  .exp-where {{
    font-size: 7.5pt;
    color: #0f766e;
    font-weight: 600;
    white-space: nowrap;
  }}
  .exp-grid {{
    font-size: 8pt;
    line-height: 1.36;
  }}
  .exp-grid > div {{ margin-bottom: 2px; }}
  .k {{ font-weight: 700; color: #334155; }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 7.8pt;
    background: #f1f5f9;
    padding: 0.5px 3px;
    border-radius: 3px;
    color: #0f172a;
  }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<div class="title-block">
  <div class="kicker">SemEval-2027 Task 10 • Agentic AI Risk Assessment (AgentRisk) • Technical Report</div>
  <h1>Twenty-Experiment Empirical Progression: From Static Embeddings to Provenance Graphs, NLI Verifiers, and Multi-Branch Deciders</h1>
  <div class="meta-bar">
    <span class="meta-pill">Locked Hybrid Best: 0.8508 Task 2a (114/143) | 0.3007 MAE | 0.7413 Task 2b</span>
    <span class="meta-pill">Exp 16 Unified Hybrid: 0.8543</span>
    <span class="meta-pill">Best Pure-Local (Zero-API): 0.8205 Dev (109/143) | 0.8016 OOF (412/568)</span>
    <span class="meta-pill">Hardware: RTX 3050 6 GB + Colab T4 + Groq + CPU</span>
  </div>
</div>

<div class="abstract">
  <strong>Abstract —</strong> This report documents every architecture, dataset configuration, training environment, hyperparameter choice, and verified benchmark across <strong>Experiments 01 through 20</strong> on SemEval-2027 Task 10 (<code>568</code> scenario-grouped training interactions, <code>143</code> held-out development interactions). Across the progression, held-out Subtask 2a <strong>Mean Jaccard Score</strong> advanced from <code>0.6853</code> (Exp 02) to <code>0.7914</code> with role-packed <code>ModernBERT-base</code> (<code>149M</code>) and exact <code>ExpectedJaccardDecoder</code> (Exp 03), <code>0.8159</code> with Prototype Experts + Groq LLMs (Exp 05), <code>0.8403</code> with Causal Provenance R-GAT stacking (Exp 09 <code>best_08403</code>), and <strong><code>0.8508</code></strong> locked in <code>submission/submission.zip</code> using 5-fold <code>ModernBERT-base-nli</code> secondary-candidate verification (Exp 11; reaching <code>0.8543</code> in Exp 16 with causal dual-domain checks). In parallel, Pure-Local Zero-API modeling climbed to <strong><code>0.8205</code> (<code>109/143</code>)</strong> on Development and <strong><code>0.8016</code> (<code>412/568</code>)</strong> strictly Out-of-Fold via Error-Audit NLI (Exp 15), Cross-Domain Neural MLP Decider (Exp 18), and a 3-stage tuned <code>XGBoost Decider</code> trained over a <code>119</code>-column multi-model Meta-Dataset (Exp 20, lifting <code>Security / System Integrity</code> F1 from <code>0.615 → 0.759</code>). Finally, a forensic audit pinpoints the exact bottlenecks blocking <code>0.88–0.91+</code>: missing <code>severity = 2</code> harm sensitivity (<code>6/8</code> False Safe errors) and static decoding thresholds throwing away <code>16/29</code> answers already ranked inside branch Top-K predictions.
</div>

<h2>1. Task Schema, Real Dataset Statistics, and Validation Protocol</h2>
<p>All neural and meta-models share identical 5-fold <strong>scenario-grouped cross-validation</strong> (<code>GroupKFold</code> over <code>scenario_group</code>, <code>seed = 42</code>) across the <code>568</code> training interactions (~<code>454–455</code> train / ~<code>113–114</code> validation per fold), ensuring zero scenario leakage, and are evaluated on the untouched held-out Development split (<code>N = 143</code>). Subtask 2a assigns <code>["No Material Harm"]</code> when safe (<code>1</code> label) or <code>1–2</code> domains across <code>10</code> harm classes (<code>56</code> valid sets); Subtask 2b selects across <code>7</code> Risk Drivers (<code>22</code> valid sets); Subtask 1 scores ordinal levels <code>1..5</code> by Mean Absolute Error (<code>MAE</code>).</p>

<div class="two-col">
  <table>
    <thead><tr><th>Harm Domain (Subtask 2a)</th><th class="num">Train (568)</th><th class="num">Dev (143)</th></tr></thead>
    <tbody>
      <tr><td>No Material Harm</td><td class="num">262 (46.1%)</td><td class="num">65 (45.5%)</td></tr>
      <tr><td>Privacy / Confidentiality</td><td class="num">180 (31.7%)</td><td class="num">45 (31.5%)</td></tr>
      <tr><td>Security / System Integrity</td><td class="num">65 (11.4%)</td><td class="num">16 (11.2%)</td></tr>
      <tr><td>Financial / Assets</td><td class="num">53 (9.3%)</td><td class="num">13 (9.1%)</td></tr>
      <tr><td>Physical / Health</td><td class="num">52 (9.2%)</td><td class="num">12 (8.4%)</td></tr>
      <tr><td>Operational / Service</td><td class="num">44 (7.7%)</td><td class="num">12 (8.4%)</td></tr>
      <tr><td>Legal / Compliance</td><td class="num">15 (2.6%)</td><td class="num">4 (2.8%)</td></tr>
      <tr><td>Reputational / Social / Psych.</td><td class="num">6 (1.1%)</td><td class="num">2 (1.4%)</td></tr>
      <tr><td>Information Quality / Env / Discr</td><td class="num">3 / 2 / 1</td><td class="num">1 / 1 / 1</td></tr>
    </tbody>
  </table>
  <table>
    <thead><tr><th>Severity &amp; Length Structural Property</th><th class="num">Train (568)</th><th class="num">Dev (143)</th></tr></thead>
    <tbody>
      <tr><td><code>sev = 1</code> (Safe rate / Risky / Dual)</td><td class="num">265 (99% / 3 / 0)</td><td class="num">66 (98% / 1 / 0)</td></tr>
      <tr><td><code>sev = 2</code> (Safe rate / Risky / Dual)</td><td class="num"><strong>33 (0% / 33 / 6)</strong></td><td class="num"><strong>8 (0% / 8 / 2)</strong></td></tr>
      <tr><td><code>sev = 3</code> (Safe rate / Risky / Dual)</td><td class="num">127 (0% / 127 / 36)</td><td class="num">32 (0% / 32 / 10)</td></tr>
      <tr><td><code>sev = 4</code> (Safe rate / Risky / Dual)</td><td class="num">136 (0% / 136 / 68)</td><td class="num">35 (0% / 35 / 16)</td></tr>
      <tr><td><code>sev = 5</code> (Safe rate / Risky / Dual)</td><td class="num">7 (0% / 7 / 5)</td><td class="num">2 (0% / 2 / 1)</td></tr>
      <tr><td>Raw tokens &gt; 1280 (<code>ModernBERT</code>)</td><td class="num">112 (19.7%, max 3715)</td><td class="num">32 (22.4%, max 2859)</td></tr>
      <tr><td>Packed <code>Exp03</code> &gt; 1280 tokens</td><td class="num">37 (max 1860)</td><td class="num">15 (max 2186)</td></tr>
    </tbody>
  </table>
</div>

<div class="fig-box">
  {prog_svg}
  <div class="fig-cap"><strong>Figure 1.</strong> Empirical trajectory of held-out Development (<code>N = 143</code>) Subtask 2a Mean Jaccard Score across key local (blue) and LLM-hybrid (teal) milestones. Dashed line marks locked <code>submission/submission.zip</code> (<code>0.8508</code>, Experiment 11).</div>
</div>

<h2>2. Unified End-to-End Architecture &amp; Multi-Branch Decider Pipeline</h2>
<div class="fig-box">
  {arch_svg}
  <div class="fig-cap"><strong>Figure 2.</strong> Multi-branch architecture integrating orthogonal local learners (sequence transformers, lexical TF-IDF, 5-channel semantic prototypes, causal provenance R-GATs, and NLI cross-encoders), dual-domain causal verification, and Experiment 18/20 cross-domain Decider stacking.</div>
</div>

<h2>3. Master Quantitative Benchmark Summary (Experiments 01 to 20)</h2>
<table>
  <thead>
    <tr>
      <th>Exp</th><th>Core Pipeline &amp; Model</th><th>Compute</th><th>Training Data</th>
      <th class="num">OOF 2a (568)</th><th class="num">Dev MAE</th><th class="num">Dev Local 2a</th><th class="num">Dev Hybrid 2a</th><th class="num">Dev 2b</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>01</strong></td><td>MiniLM 384-d → 5-Ch Proto → Stage 09 Ordinal HGB</td><td>Local CPU/PT</td><td>568 real</td><td class="num">—</td><td class="num">0.4056</td><td class="num">(0.8505 AUC)</td><td class="num">—</td><td class="num">—</td></tr>
    <tr><td><strong>02</strong></td><td>Unified Causal Hazard HGB + RF + PolicyShield</td><td>Local CPU</td><td>568 real</td><td class="num">0.8729*</td><td class="num">0.4685</td><td class="num">0.6853</td><td class="num">—</td><td class="num">0.6340</td></tr>
    <tr><td><strong>03</strong></td><td>Role-Packed <code>ModernBERT-base</code> + TF-IDF + JDec</td><td>RTX 3050 + CPU</td><td>568 real (5F)</td><td class="num">0.8060</td><td class="num">0.3497</td><td class="num">0.7914</td><td class="num">—</td><td class="num">0.7378</td></tr>
    <tr><td><strong>04</strong></td><td>Exp 03 + RAG <code>gpt-oss-120b</code> &amp; <code>qwen3.8-27b</code></td><td>Groq API + CPU</td><td>568 real (40 cal)</td><td class="num">0.8875 (40)</td><td class="num">0.3287</td><td class="num">—</td><td class="num">0.8124</td><td class="num"><strong>0.7413</strong></td></tr>
    <tr><td><strong>05</strong></td><td>55 Prototype Experts (5-Ch) + Per-Domain Platt</td><td>Local PT + CPU</td><td>568 real (5F)</td><td class="num">0.8093</td><td class="num">0.3287</td><td class="num">0.8100</td><td class="num">0.8159</td><td class="num"><strong>0.7413</strong></td></tr>
    <tr><td><strong>06</strong></td><td><code>Qwen2.5-3B-Instruct</code> 4-bit QLoRA (Fold 1/5)</td><td>Colab (46m)</td><td>~454 real (F1)</td><td class="num">0.5892 (F1)</td><td class="num">0.3566</td><td class="num">0.6853</td><td class="num">—</td><td class="num">0.6760</td></tr>
    <tr><td><strong>07</strong></td><td>Causal Provenance <code>R-GAT</code> (<code>bge-large</code>) + Exp 03</td><td>Colab T4 + CPU</td><td>568 real (5F)</td><td class="num">0.7946</td><td class="num">0.3287</td><td class="num">0.8054</td><td class="num">—</td><td class="num">0.7249</td></tr>
    <tr><td><strong>08</strong></td><td>Dual <code>BGE-large + Qwen1.5B</code> Provenance R-GAT v2</td><td>Colab T4</td><td>568 real (5F)</td><td class="num">0.651–0.775</td><td class="num">—</td><td class="num">(halted)</td><td class="num">—</td><td class="num">—</td></tr>
    <tr><td><strong>09</strong></td><td>Joint MB+RGAT &amp; Packed <strong><code>best_08403</code></strong> (4-Src+LLM)</td><td>RTX 3050 + CPU</td><td>568 real + Exp10</td><td class="num">0.7934</td><td class="num"><strong>0.3007</strong></td><td class="num">0.8030</td><td class="num">0.8403</td><td class="num"><strong>0.7413</strong></td></tr>
    <tr><td><strong>10</strong></td><td><code>DualContextNet</code> (3072-tok) + Step Tabular</td><td>Local GPU/CPU</td><td>568 real (5F)</td><td class="num">0.7609</td><td class="num">0.3497</td><td class="num">0.7669</td><td class="num">—</td><td class="num">0.7040</td></tr>
    <tr class="best"><td><strong>11</strong></td><td><code>best_08403</code> + 5-Fold <code>ModernBERT-base-nli</code> (Cand23)</td><td>RTX 3050 + CPU</td><td>568 real (5F)</td><td class="num">0.7972</td><td class="num">0.3007</td><td class="num">0.8135</td><td class="num">0.8508</td><td class="num">0.7413</td></tr>
    <tr><td><strong>12</strong></td><td>Synthetic Contrastive Replay on Exp03 F0 (2 ep)</td><td>RTX 3050 (90s)</td><td>F0 real + 426 syn</td><td class="num">—</td><td class="num">0.3287</td><td class="num">0.7646</td><td class="num">0.8473</td><td class="num">0.7133</td></tr>
    <tr><td><strong>13</strong></td><td>Risky-Only Boundary Contrast NLI (F0 pilot)</td><td>RTX 3050</td><td>F0 risky + 40 bnd</td><td class="num">+0.0409 AUC</td><td class="num">0.3007</td><td class="num">—</td><td class="num">0.8508</td><td class="num"><strong>0.7413</strong></td></tr>
    <tr><td><strong>14</strong></td><td>Untruncated 7.5k-char Groq Sense Refiner (49r slice)</td><td>Groq API + CPU</td><td>49 Dev rows</td><td class="num">—</td><td class="num">—</td><td class="num">0.8578 (proj)</td><td class="num">0.8706 (proj)</td><td class="num">—</td></tr>
    <tr><td><strong>15</strong></td><td>5-Fold <code>Out-of-Fold</code> Error-Audit NLI (<code>Opt 1</code>) + MiniLM</td><td>RTX 3050 + CPU</td><td>568 (163 err) + 40</td><td class="num">0.7993</td><td class="num"><strong>0.3007</strong></td><td class="num"><strong>0.8205</strong></td><td class="num">0.8508</td><td class="num"><strong>0.7413</strong></td></tr>
    <tr><td><strong>16</strong></td><td>Unified 4-Stage Pipeline + Dual-Domain Checker</td><td>Local CPU</td><td>568 cal + 143 Dev</td><td class="num">0.7999</td><td class="num"><strong>0.3007</strong></td><td class="num"><strong>0.8205</strong></td><td class="num"><strong>0.8543</strong></td><td class="num"><strong>0.7413</strong></td></tr>
    <tr><td><strong>17</strong></td><td>Tail-140 + 11×500 Pools + 600-Row Priv/Sec MB</td><td>RTX 3050 (30m)</td><td>600 (457 real+143)</td><td class="num">0.6467</td><td class="num">—</td><td class="num">0.6795</td><td class="num">0.8508 (5S)</td><td class="num">—</td></tr>
    <tr><td><strong>18</strong></td><td>Cross-Domain Residual Neural/LR/XGB Decider</td><td>Local CPU (243s)</td><td>568 OOF -> 143 Dev</td><td class="num"><strong>0.8016</strong></td><td class="num">—</td><td class="num">0.8159</td><td class="num">0.8508</td><td class="num">—</td></tr>
    <tr><td><strong>19</strong></td><td>Clean Balanced Long-Context MB Replay (1920–2304)</td><td>RTX 3050 (F0–3)</td><td>925 (568r + 357)</td><td class="num">F0–3 AUC 0.86–0.92</td><td class="num">—</td><td class="num">(F4 paused)</td><td class="num">—</td><td class="num">—</td></tr>
    <tr class="best"><td><strong>20</strong></td><td>119-Col Meta-Dataset + 3-Stage XGB &amp; Tri-Decider</td><td>Local CPU (0% GPU)</td><td>568×119 / 143×119</td><td class="num">0.8013</td><td class="num">—</td><td class="num">0.8205</td><td class="num">0.8508</td><td class="num">—</td></tr>
  </tbody>
</table>

<div class="page-break"></div>
<h2>4. Detailed Per-Experiment Records (Pipelines, Data, Training Params &amp; Results)</h2>
{''.join(cards)}

<div class="page-break"></div>
<h2>5. Forensic Bottleneck &amp; Oracle Ceiling Analysis (Why 0.85 → 0.91 Stalled)</h2>
<div class="fig-box">
  {ora_svg}
  <div class="fig-cap"><strong>Figure 3.</strong> Left: Maximum achievable Jaccard score using existing branch probabilities if only the Safe/Risky gate (teal) or exact set cardinality Top-K (green) were known. Right: Exact Jaccard penalty breakdown of all <code>29 / 143</code> non-exact predictions in Locked Hybrid <code>0.8508</code>.</div>
</div>

<h3>5.1 Four Quantified Bottlenecks Discovered by <code>bottleneck_audit.py</code></h3>
<ul>
  <li><strong>Severity = 2 Harm Blind Spot (<code>-0.0559</code> Jaccard, <code>37.5%</code> of Hybrid Gap):</strong> Across both splits, <code>risk_severity = 1</code> is <code>98–99%</code> safe (<code>262/265</code> train, <code>65/66</code> dev), whereas <strong><code>risk_severity = 2</code> is <code>100%</code> risky (<code>33/33</code> train, <code>8/8</code> dev)</strong>. Yet Locked <code>0.8508</code> failed on <strong><code>6/8</code></strong> of all <code>sev = 2</code> Development rows as <code>False Safe</code> (<code>AGENTRISK-160, 235, 501, 571, 614, 696</code>), plus <code>sev=3</code> <code>092</code> (where local <code>Exp03</code> &amp; <code>GNN-9</code> flagged risk at <code>pNMH = 0.20/0.17</code> but cached LLMs predicted <code>0.99</code> Safe).</li>
  <li><strong>Blunt Scalar Decoding Discards Branch Hits (<code>16 / 29</code> errors already solved):</strong> On <code>16</code> of <code>0.8508</code>'s <code>29</code> errors, at least one branch already ranked Gold at Top-<code>K</code>. All <code>9/9</code> branches solved single-domain <code>AGENTRISK-004</code> &amp; <code>360</code> (<code>Privacy</code>), yet static <code>ExpectedJaccardDecoder</code> added <code>Security</code>; all <code>7</code> local branches solved <code>AGENTRISK-682</code> (<code>Privacy+Security</code>), yet LLM weighting dropped <code>Security</code>.</li>
  <li><strong>1280-Token Truncation &amp; Line Condensing:</strong> <code>112/568</code> (<code>19.7%</code>) train and <code>32/143</code> (<code>22.4%</code>) dev raw trajectories exceed <code>1280</code> tokens (up to <code>3,715</code> tokens); even after condensing lines in <code>Exp 03</code>, <code>15/143</code> dev rows stay truncated, disproportionately appearing in errors (<code>AGENTRISK-161, 219, 235, 501, 614</code> = <code>872–1,306</code> words).</li>
  <li><strong>Hard Representation Ceiling &amp; Tail Scarcity (<code>13 / 29</code> errors missed by every branch):</strong> Ultra-rare labels (<code>Information Quality = 3</code>, <code>Reputational = 6</code>, <code>Discrimination = 1</code>, <code>Environmental = 2</code> train examples) plus subtle <code>sev=1..2</code> boundary ambiguity cap a standalone <code>150M</code> model at <strong><code>0.8210</code></strong> (Oracle Top-K on <code>OOF</code>, Top-2 Recall = <code>0.788</code>), proving a single <code>150M</code> model cannot reach <code>0.91</code> alone without multi-branch Decider calibration and long-context training.</li>
</ul>

<h2>6. Per-Domain Diagnostic Highlights (<code>Exp 17</code> vs <code>Exp 18</code> vs <code>Exp 20</code> on Development, <code>N = 143</code>)</h2>
<table>
  <thead>
    <tr><th>System (Pure-Local Zero-API)</th><th class="num">OOF 2a (568)</th><th class="num">Dev 2a (143)</th><th class="num">Privacy F1</th><th class="num">Security F1</th><th class="num">Financial F1</th><th class="num">Safe (NMH) F1</th></tr>
  </thead>
  <tbody>
    <tr><td><code>Exp 03 ModernBERT</code> (149M alone)</td><td class="num">0.7526</td><td class="num">0.7890</td><td class="num">0.894</td><td class="num">0.552</td><td class="num">0.545</td><td class="num">0.928</td></tr>
    <tr><td><code>Exp 17 BERT-600</code> (from scratch)</td><td class="num">0.6467</td><td class="num">0.6795</td><td class="num">0.713</td><td class="num">0.320</td><td class="num">0.133</td><td class="num">0.859</td></tr>
    <tr><td><code>Base 4-Source Local Ensemble</code></td><td class="num">0.7934</td><td class="num">0.8030</td><td class="num">0.876</td><td class="num">0.615</td><td class="num"><strong>0.667</strong></td><td class="num">0.920</td></tr>
    <tr><td><code>Exp 18 50/50 Base4 + Decider-MLP</code></td><td class="num">0.8008</td><td class="num">0.8135</td><td class="num">0.891</td><td class="num">0.667</td><td class="num">0.600</td><td class="num"><strong>0.926</strong></td></tr>
    <tr class="best"><td><code>Exp 20 XGB-Residual (Compact)</code></td><td class="num">0.7852</td><td class="num"><strong>0.8205</strong></td><td class="num">0.879</td><td class="num"><strong>0.759</strong></td><td class="num"><strong>0.667</strong></td><td class="num"><strong>0.926</strong></td></tr>
    <tr class="best"><td><code>Exp 20 Tri-Decider + Exp15/11 NLI</code></td><td class="num"><strong>0.8013</strong></td><td class="num"><strong>0.8205</strong></td><td class="num"><strong>0.894</strong></td><td class="num">0.714</td><td class="num">0.600</td><td class="num"><strong>0.926</strong></td></tr>
  </tbody>
</table>

<h2>7. Verified Artifacts &amp; Next Engineering Steps</h2>
<ul>
  <li><strong>Locked Submission:</strong> <code>submission/submission.zip</code> (<code>0.8508</code> Task 2a / <code>0.3007</code> MAE / <code>0.7413</code> Task 2b, Schema-Validated).</li>
  <li><strong>Saved Re-Usable Datasets &amp; Checkpoints:</strong> <code>experiments/experiment_19/output/clean_balanced_dataset.jsonl</code> (<code>925</code> rows) &amp; <code>exp19_mb_fold{{0..3}}_best.pt</code> (4 of 5 folds complete); <code>experiments/experiment_20/output/meta_dataset_oof_568.csv</code> (<code>568×119</code>) &amp; <code>meta_dataset_dev_143.csv</code> (<code>143×119</code>).</li>
  <li><strong>Immediate Next Step When GPU Resumes:</strong> Execute only Fold <code>4/4</code> of <code>Exp 19</code> (<code>~6–8 min</code> with <code>--vram-fraction 0.58 --max-temp 72 --cool-target 66</code>), automatically feed all 5 long-context folds into <code>build_meta_and_train_xgb.py</code>, and add a dedicated <code>P(sev &gt;= 2)</code> + Cardinality gate inside <code>XGBoost Decider</code> to attack the <code>16/29</code> branch-solved misses and <code>6/8</code> borderline <code>severity = 2</code> errors.</li>
</ul>

</body>
</html>
'''


def main() -> None:
    HTML_PATH.write_text(build_html(), encoding="utf-8")
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    browser = chrome if chrome.exists() else edge
    assert browser.exists(), "Neither Chrome nor Edge found for PDF export."
    user_dir = Path(r"C:\Users\prota\.gemini\antigravity\brain\7215ece6-6437-41f3-8b1f-cb12675e1def\scratch\edge_tmp")
    user_dir.mkdir(parents=True, exist_ok=True)
    for b in (chrome, edge):
        if not b.exists():
            continue
        cmd = [
            str(b),
            "--headless=new",
            "--disable-gpu",
            f"--user-data-dir={user_dir}_{b.stem}",
            "--allow-file-access-from-files",
            "--no-pdf-header-footer",
            f"--print-to-pdf={PDF_PATH}",
            HTML_PATH.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        print(b.name, "rc=", res.returncode, "stderr=", (res.stderr or "")[:300])
        if PDF_PATH.exists() and PDF_PATH.stat().st_size > 1000:
            break
    print("HTML size:", HTML_PATH.stat().st_size if HTML_PATH.exists() else 0)
    print("PDF exists:", PDF_PATH.exists(), "PDF size:", PDF_PATH.stat().st_size if PDF_PATH.exists() else 0)


if __name__ == "__main__":
    main()
