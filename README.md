# Safety-Critical Adaptive-Lasso CBF-DeePC for Robotic Surgery in Compliant Tissue

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Solvers: OSQP + SciPy](https://img.shields.io/badge/solvers-OSQP%20%7C%20SciPy-0D9488.svg)](https://osqp.org/)
[![3D Visuals: MuJoCo 3.5 + Blender 4.5](https://img.shields.io/badge/3D-MuJoCo%203.5%20%7C%20Blender%204.5-EA580C.svg)](https://www.blender.org/)
[![Theory: ISA Transactions 2026](https://img.shields.io/badge/ISA%20Transactions%202026-10.1016%2Fj.isatra.2026.01.035-1B365D.svg)](https://doi.org/10.1016/j.isatra.2026.01.035)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **100% model-free, open-source Python (`OSQP` + `SciPy` + `MuJoCo 3.5` + `Blender 4.5 LTS`)** demonstration of **Adaptive-Lasso Online Data-Enabled Predictive Control (DeePC)** paired with a **Parallel Model-Free Discrete-Time Control Barrier Function (CBF-QP) Safety Filter**, applied to **laparoscopic robotic surgery navigating unknown nonlinear viscoelastic tissue with breathing-induced (`0.22 Hz`) and cardiac-pulsing (`1.10 Hz`) critical anatomical no-go zones**.
>
> Based on the theoretical framework of:
> **A. C. Erüst, F. Y. Taşcıkaraoğlu, and İ. B. Küçükdemiral**, *"Safety-critical data-enabled predictive control for wheeled mobile robot,"* **ISA Transactions**, vol. 170, pp. 92–101, 2026 ([DOI: 10.1016/j.isatra.2026.01.035](https://doi.org/10.1016/j.isatra.2026.01.035)).

---

## Photorealistic Blender 4.5 Endoscopic Showcase

<p align="center">
  <img src="media/surgical_blender_endoscopic.gif" alt="Photorealistic Blender 4.5 Endoscopic Robotic Surgery with Adaptive-Lasso CBF-DeePC" width="100%">
</p>

*Blender 4.5 LTS EEVEE Next raytraced endoscopic render:* An articulated laparoscopic surgical probe navigates across living wet **soft liver parenchyma** into a **stiff collagen-rich fibrotic tumor margin** while avoiding **5 breathing (`0.22 Hz`) and cardiac-pulsing (`1.10 Hz`) anatomical keep-out structures** (Left Hepatic Artery, Main Portal Vein, Hepatic Nerve Plexus, Common Bile Duct, Inferior Vena Cava). Holographic Augmented-Reality Discrete-Time CBF rings shift from cyan to warning amber-red whenever the model-free CBF-QP safety filter actively deflects the surgical tip — achieving **zero vessel punctures across all 112 benchmark & Monte Carlo runs** without using any equations of the robot or tissue physics.

---

## Reproducible 3D MuJoCo Articulated Manipulator + Live CBF Safety Radar

<p align="center">
  <img src="media/surgical_mujoco_hud.gif" alt="3D MuJoCo Articulated Surgical Manipulator and Live Endoscopic CBF Radar" width="100%">
</p>

*Out-of-the-box reproducible Python render (`MuJoCo 3.5` + `Matplotlib`):* Left shows the 3D Remote-Center-of-Motion (RCM) trocar kinematics and translucent 3D CBF safety shields; top-right displays the live nominal DeePC velocity command $u_k^p$ (gray arrow) vs. the CBF-QP deflected safe command $u_k^{\mathrm{safe}}$ (emerald/orange arrow); bottom-right monitors real-time minimum vessel clearance $h_c(t) > 0$.

---

## Key Highlights

- **Zero Plant Model Required (Online Shift-Centered Hankel DeePC):** Collects a brief, sub-centimeter safe PBRS excitation sequence inside a verified calibration patch, then runs online sliding-window Hankel updates with affine fundamental-lemma constraint $\sum_i \alpha_i = 1$ (Theorem 1) and artificial local equilibrium $(u^s, y^s)$ (Eq. 9c) — solving in **`5.2–8.3 ms`** (`> 120 Hz` real-time capable) via sparse `OSQP`.
- **Statistically Verified Adaptive-Lasso Regularization (Eq. 9a & 9e):** Dynamically re-weights Hankel columns by $w_i \propto (\lvert\alpha_i^{\mathrm{ini}}\rvert + \epsilon)^{-\gamma_l}$ using a data-consistent past-window oracle estimate. Across **50 randomized Monte Carlo seeds** (Case 2 soft-to-fibrotic biopsy), Adaptive Lasso reduces mean tracking error from **`21.70 mm` to `19.24 mm`** (**`-11.3%` total MSE**, **`t = 5.10`**, **$p = 5.42 \times 10^{-6}$**, 95% CI `[1.49, 3.42] mm`) with **`0 / 50` collisions**, and achieves **`0.84 mm`** final fibrotic steady-state accuracy vs. **`6.67 mm`** for a mismatched dry-kinematic CBF-NMPC (**7.9× finer fibrotic precision**).
- **100% Model-Free Discrete-Time CBF-QP Safety Filter (Eqs. 10–11):** Estimates local one-step tissue transitions $\Delta y_k \approx \hat{B}_{\mathrm{loc}} u_k + \hat{d}_{\mathrm{loc}}$ directly from exponentially-weighted raw I/O transitions and enforces exact Cauchy–Schwarz global supporting-hyperplane discrete-time barrier constraints across all static and breathing/pulsing vessels simultaneously, including Theorem 2 online residual buffering $\epsilon_c + \beta_0(\epsilon)$ — reaching **all 4 multi-site biopsy targets (`B1–B4`) within `< 0.85 mm`** in Case 3 without a single vessel puncture.
- **Dual 3D Visualization Pipelines:** Ships both an instant **MuJoCo 3.5** articulated surgical renderer (`python -m src.run_benchmark`) and a full **Blender 4.5 LTS** photorealistic subsurface-scattering endoscopic rendering script (`blender_pipeline/render_surgical_blender.py`).

---

## 1. Control Architecture & Mathematical Formulation

<p align="center">
  <img src="media/diagrams/surgical_cbf_deepc_architecture.png" alt="Adaptive-Lasso Online DeePC and Model-Free Discrete-Time CBF-QP Architecture" width="100%">
  <br>
  <em>Full model-free closed-loop architecture (<a href="diagrams/surgical_cbf_deepc_architecture.tex">diagrams/surgical_cbf_deepc_architecture.tex</a>).</em>
</p>

### 1.1 Unknown Nonlinear Compliant-Tissue Surgical Plant

The surgical end-effector pose $\zeta(t) = [x_r(t),\; y_r(t),\; \theta_r(t)]^{\top} \in \mathbb{R}^3$ (planar tip coordinates over a $200\,\text{mm} \times 200\,\text{mm}$ laparoscopic liver bed plus tool yaw) responds to body-frame velocity commands $u(t) = [v_x(t),\; v_y(t),\; \omega_r(t)]^{\top} \in \mathbb{U}$ ($\lvert v_x \rvert, \lvert v_y \rvert \le 36\,\text{mm/s}$, $\lvert \omega_r \rvert \le 1.25\,\text{rad/s}$). Inside the simulator (integrated via 10-substep RK4 at $\delta_t = 0.1\,\text{s}$ and **completely hidden from the controller**), the true plant obeys:

$$
\dot{\zeta}(t) = R(\theta_r)\, G_{\mathrm{tissue}}(\zeta)\, u(t) + f_{\mathrm{visco}}(\zeta) + d_{\mathrm{breath}}(t)
$$

where a smooth spatial stiffness field $s(x, y) \in [0, 1]$ transitions from **soft liver parenchyma** ($x < 15\,\text{mm}$, mobility $0.94$, anisotropic coupling $0.04$) into a **stiff collagenous fibrotic tumor margin** ($x \ge 15\,\text{mm}$, mobility $0.64$, anisotropic fiber deflection $0.18$, nonlinear cubic Kelvin–Voigt elastic pull $f_{\mathrm{visco}}$), perturbed by respiratory organ drift ($0.22\,\text{Hz}$) and bounded optical/EM tracker noise ($\sigma_{xy} = 0.22\,\text{mm}$).

### 1.2 Shift-Centered Sliding Hankel Matrix & Adaptive-Lasso DeePC (Eqs. 7–9)

<p align="center">
  <img src="media/diagrams/adaptive_lasso_hankel.png" alt="Shift-Centered Sliding Hankel Matrix and Adaptive Lasso Column Selection" width="98%">
  <br>
  <em>Hybrid PE-preserving sliding Hankel library and Adaptive Lasso weight profile (<a href="diagrams/adaptive_lasso_hankel.tex">diagrams/adaptive_lasso_hankel.tex</a>).</em>
</p>

To preserve Persistency of Excitation (Definition 2 / Theorem 1) while adapting continuously to the soft-to-fibrotic stiffness transition, we maintain a hybrid behavioral library combining $n_{\mathrm{base}} = 34$ offline safe PBRS columns with $n_{\mathrm{on}} = 38$ sliding live columns in shift-centered displacement coordinates $\Delta y_\tau^{(c)} = y_{c+\tau} - y_c$. At each time step $k$, the controller solves the sparse convex QP (**Eqs. 9a–9e**):

$$
\min_{\alpha,\,\sigma,\,\eta,\,\hat{u},\,\Delta\hat{y},\,u^s,\,\Delta y^s} \;
\lambda_\sigma \|\sigma\|_2^2 + \lambda_l \sum_{i=1}^{n_\alpha} w_i(k)\, \eta_i
+ \|\Delta y^s - \Delta y^f\|_P^2
+ \sum_{j=0}^{N-1} \Big(\|\hat{u}_j - u^s\|_R^2 + \|\Delta\hat{y}_j - \Delta y^s\|_Q^2\Big)
$$

subject to:

$$
\begin{bmatrix} U_p \\ Y_p \\ U_f \\ Y_f \end{bmatrix} \alpha =
\begin{bmatrix} u_{\mathrm{ini}} \\ \Delta y_{\mathrm{ini}} + \sigma \\ \hat{u} \\ \Delta\hat{y} \end{bmatrix}, \qquad
\begin{bmatrix} \hat{u}_{[N-\nu:N-1]} \\ \Delta\hat{y}_{[N-\nu:N-1]} \end{bmatrix} =
\begin{bmatrix} \mathbf{1}_\nu \otimes u^s \\ \mathbf{1}_\nu \otimes \Delta y^s \end{bmatrix}, \qquad
\sum_{i=1}^{n_\alpha} \alpha_i = 1, \qquad
\eta_i \ge \alpha_i,\;\; \eta_i \ge -\alpha_i
$$

with box constraints $\hat{u}_j, u^s \in \mathbb{U}$ and $y_{\mathrm{anchor}} + \Delta\hat{y}_j \in \mathbb{Y}$. Under **Adaptive Lasso**, each column weight adapts online as $w_i(k) \propto (\lvert\alpha_i^{\mathrm{ini}}\rvert + \epsilon)^{-\gamma_l}$ (vs. fixed uniform $w_i \equiv 1$ for the baseline), suppressing noisy/stale soft-tissue columns while releasing shrinkage bias on locally active trajectories.

### 1.3 Model-Free Discrete-Time CBF-QP Safety Filter (Eqs. 10–11)

<p align="center">
  <img src="media/diagrams/surgical_field_cbf_geometry.png" alt="Compliant Liver Field and Supporting-Hyperplane Discrete-Time CBF-QP Geometry" width="98%">
  <br>
  <em>Anatomical field geometry and global supporting-hyperplane Discrete-Time CBF-QP (<a href="diagrams/surgical_field_cbf_geometry.tex">diagrams/surgical_field_cbf_geometry.tex</a>).</em>
</p>

Each critical vessel or nerve bundle $j \in \{1, \dots, M_{\mathrm{obs}}\}$ moves with respiratory oscillation ($0.22\,\text{Hz}$) and cardiac pulsation ($1.10\,\text{Hz}$), defining the time-varying barrier function (**Eq. 11**):

$$
h_{c,j}(\zeta_k, t_k) = \sqrt{\bigl(x_r(t_k) - x_{o,j}(t_k)\bigr)^2 + \bigl(y_r(t_k) - y_{o,j}(t_k)\bigr)^2} - \bigl(r_r + r_{o,j}(t_k)\bigr) \ge 0.
$$

Using an exponentially-weighted ridge least-squares estimate $\Delta y_k \approx \hat{B}_{\mathrm{loc}} u_k + \hat{d}_{\mathrm{loc}}$ computed purely from recent raw I/O transitions (zero model equations), and exploiting Cauchy–Schwarz global convexity $\|v\|_2 \ge n_j^{\top} v$ along the unit normal $n_j = (p_k - p_{o,j}(t_{k+1})) / \|p_k - p_{o,j}(t_{k+1})\|_2$, the parallel safety filter solves (**Eqs. 10a–10c**):

$$
u_k^{\mathrm{safe}} = \arg\min_{u \in \mathbb{U}} \|u_k^p - u\|_2^2 \qquad \text{s.t.} \quad
n_j^{\top}\!\bigl(p_k + \hat{B}_{\mathrm{loc},xy} u + \hat{d}_{\mathrm{loc},xy} - p_{o,j}(t_{k+1})\bigr) \ge r_r + r_{o,j}(t_{k+1}) + (1 - \gamma)\, h_{c,j}(\zeta_k, t_k) + \epsilon_c(k) \quad \forall j.
$$

---

## 2. Simulation & Controller Parameters

| Parameter | Symbol | Value | Unit / Description |
| :--- | :---: | :---: | :--- |
| Sampling period | $\delta_t$ | $0.10$ | $\text{s}$ ($10\,\text{Hz}$ surgical loop) |
| Surgical probe tip radius | $r_r$ | $5.5$ | $\text{mm}$ |
| Operative field & velocity limits | $\mathbb{Y},\; \mathbb{U}$ | $\pm 105\,\text{mm},\; \pm 36\,\text{mm/s},\; \pm 1.25\,\text{rad/s}$ | $210 \times 210\,\text{mm}$ liver field |
| Tissue mobility (soft $\to$ fibrotic) | $\mu_{\mathrm{mob}}$ | $0.94 \to 0.64$ | Unknown spatial stiffness jump at $x \ge 15\,\text{mm}$ |
| Anisotropic fiber coupling | $c_{\mathrm{aniso}}$ | $0.04 \to 0.18$ | Unmodeled cross-axis tissue deflection |
| Respiratory & cardiac frequencies | $f_{\mathrm{breath}},\; f_{\mathrm{heart}}$ | $0.22\,\text{Hz},\; 1.10\,\text{Hz}$ | $13.2$ breaths/min, $66$ bpm arterial pulse |
| Optical/EM tracker noise | $\sigma_{xy},\; \sigma_\theta$ | $0.22\,\text{mm},\; 3.5\,\text{mrad}$ | Bounded Gaussian measurement noise |
| Horizon & past window | $(N,\; \nu)$ | $(10,\; 2)$ | Hankel depth $L = 12$ |
| PBRS base + sliding online columns | $(S_{\mathrm{PBRS}},\; n_{\mathrm{base}},\; n_{\mathrm{on}})$ | $(62,\; 34,\; 38)$ | Full row rank $\mathrm{rank}(H_L(u^d)) = 36$ |
| Stage & terminal weights (scaled) | $Q,\; R,\; P$ | $\mathrm{diag}(50,50,5),\; \mathrm{diag}(8,8,4),\; \mathrm{diag}(650,650,80)$ | Table 1 scaling ($1$ internal unit $= 40\,\text{mm}$) |
| Adaptive Lasso parameters | $(\lambda_\sigma,\; \lambda_l,\; \gamma_l,\; \epsilon)$ | $(1.5\times 10^4,\; 8.0,\; 0.70,\; 5\times 10^{-4})$ | Eq. (9a); $\gamma_l = 0$ for Fixed Lasso |
| Discrete-Time CBF-QP defaults | $\gamma,\; \epsilon_c$ | $0.45,\; 1.8\,\text{mm}$ | Exact Eq. (10b) plus Theorem 2 residual buffer $1.8\,\bar{e}_{\mathrm{pred}}$ |

---

## 3. Verified Results & 50-Seed Monte Carlo Ablation

All metrics below are reproduced directly from [`results/surgical_metrics.json`](results/surgical_metrics.json).

### 3.1 Three Surgical Case Studies (Seed 42)

| Case Study | Controller | Mean Error MSE (mm) | Final Error (mm) | Min Vessel Clearance (mm) | CBF Interventions | Mean Solve (ms) | Vessel Collisions |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Case 1:** Circular Tumor Resection (`38 s`, 2 breathing vessels) | **Adaptive-Lasso CBF-DeePC** | **$14.09$** | **$10.34$** | **$5.04$** | $115$ ($30.3\%$) | $5.22$ | **0** |
| | Fixed-Lasso CBF-DeePC | $16.45$ | $12.21$ | $3.95$ | $110$ ($28.9\%$) | $5.45$ | **0** |
| | Nominal-Model CBF-NMPC | $8.46$ | $4.11$ | $2.34$ | $108$ ($28.4\%$) | $1.47$ | **0** |
| **Case 2:** Soft-to-Fibrotic Biopsy (`28 s`, breathing hepatic artery) | **Adaptive-Lasso CBF-DeePC** | **$20.03$** | **$0.84$** | **$5.58$** | $10$ ($3.6\%$) | $8.32$ | **0** |
| | Fixed-Lasso CBF-DeePC | $21.86$ | $1.29$ | $16.08$ | $0$ ($0.0\%$) | $12.33$ | **0** |
| | Nominal-Model CBF-NMPC | $18.08$ | $6.67$ | $4.99$ | $8$ ($2.9\%$) | $1.17$ | **0** |
| **Case 3:** 5-Vessel Breathing Corridor (`48 s`, all 4 sites `B1–B4`) | **Adaptive-Lasso CBF-DeePC** | **$13.35$** | **$0.67$** | **$5.55$** | $75$ ($15.6\%$) | $7.02$ | **0** |
| | Fixed-Lasso CBF-DeePC | $10.84$ | $0.91$ | $6.20$ | $36$ ($7.5\%$) | $8.87$ | **0** |
| | Nominal-Model CBF-NMPC | $10.15$ | $0.73$ | $3.62$ | $33$ ($6.9\%$) | $1.17$ | **0** |

> **Why fibrotic adaptation matters:** When the probe enters the unknown stiff fibrotic margin in Case 2, the mismatched dry-kinematic **Nominal CBF-NMPC** stalls **`6.67 mm`** short of the target (and drifts `2.9–3.5 mm` off the fibrotic targets `B2–B3` in Case 3) due to unmodeled viscoelastic restoring forces, whereas **model-free Adaptive-Lasso CBF-DeePC** adapts online from raw I/O data and converges to **`0.84 mm`** in Case 2 (**7.9× higher fibrotic precision**) and reaches every biopsy site `B1–B4` in Case 3 within **`< 0.85 mm`** (`0.09, 0.84, 0.82, 0.13 mm`).

### 3.2 Discrete-Time CBF $\gamma$-Sensitivity Sweep (Case 1)

| CBF Parameter $\gamma$ | Min Vessel Clearance $h_c$ (mm) | Mean Tracking MSE (mm) | CBF Interventions | Collisions | Behavior |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **$0.20$** | **$12.14$** | $22.50$ | $169$ ($44.5\%$) | **0** | Ultra-conservative wide arterial margin |
| **$0.45$** | **$5.04$** | **$14.09$** | $115$ ($30.3\%$) | **0** | Balanced surgical precision & safety |
| **$0.75$** | **$2.29$** | $14.17$ | $102$ ($26.8\%$) | **0** | Agile close-margin resection |

### 3.3 50-Seed Monte Carlo Paired $t$-Test (Adaptive vs. Fixed Lasso, Case 2)

| Metric (50 Randomized PBRS & Noise Seeds) | Fixed-Lasso CBF-DeePC | Adaptive-Lasso CBF-DeePC (Proposed) | Statistical Significance |
| :--- | :---: | :---: | :--- |
| Mean Tracking MSE $\pm$ SD | $21.70 \pm 4.71\,\text{mm}$ | **$19.24 \pm 3.54\,\text{mm}$** | **$-11.3\%$ total MSE** ($-2.46\,\text{mm}$) |
| Paired $t$-Statistic & $p$-Value | — | — | **$t = 5.10$, $p = 5.42 \times 10^{-6}$** |
| 95% Confidence Interval (MSE Reduction) | — | — | **$[1.49,\; 3.42]\,\text{mm}$** |
| Total Vessel Collisions / Min Clearance | $0 / 50$ | **$0 / 50$** (Min $h_c = 5.22\,\text{mm}$) | **100% safe across all 50 seeds** |

### 3.4 Closed-Loop Plots & Statistical Ablations

<p align="center">
  <img src="media/surgical_case1_resection.png" alt="Case 1 Circular Tumor-Margin Resection Results" width="100%">
</p>

<p align="center">
  <img src="media/surgical_ablation_and_gamma.png" alt="Case 2 Fibrotic Transition, CBF Gamma Sweep, and 50-Seed Monte Carlo Paired t-Test" width="100%">
</p>

<p align="center">
  <img src="media/surgical_case3_corridor.png" alt="Case 3 Multi-Site 5-Vessel Breathing Corridor Results" width="100%">
</p>

---

## 4. Repository Structure

```text
surgical-cbf-deepc/
├── src/
│   ├── surgical_plant.py              # Nonlinear viscoelastic parenchyma/fibrotic plant, breathing/pulsing vessels & 3 cases
│   ├── adaptive_lasso_deepc.py        # Shift-centered Adaptive-Lasso OSQP DeePC, model-free LS predictor & CBF-QP filter
│   ├── visualize.py                   # Publication plots & synchronized MuJoCo 3D + Endoscopic CBF HUD renderer
│   └── run_benchmark.py               # 3-case benchmark, gamma-sweep, 50-seed Monte Carlo & Blender JSON exporter
├── mujoco_env/
│   └── surgical_scene.py              # 3D MuJoCo articulated laparoscopic manipulator, trocar RCM IK & glowing CBF shields
├── blender_pipeline/
│   ├── render_surgical_blender.py     # Blender 4.5 LTS EEVEE Next photorealistic wet-tissue & curved-vessel renderer
│   └── compose_blender_showcase.py    # Minimal OR HUD compositor & 2-pass palette GIF encoder
├── diagrams/
│   ├── surgical_cbf_deepc_architecture.tex
│   ├── surgical_field_cbf_geometry.tex
│   ├── adaptive_lasso_hankel.tex
│   └── compile_diagrams.sh
├── media/
│   ├── surgical_blender_endoscopic.gif
│   ├── surgical_blender_photoreal.png
│   ├── surgical_mujoco_hud.gif
│   ├── surgical_case1_resection.png
│   ├── surgical_ablation_and_gamma.png
│   ├── surgical_case3_corridor.png
│   └── diagrams/                      # Compiled 260 DPI TikZ diagrams
├── results/
│   ├── surgical_metrics.json          # Complete verified benchmark & 50-seed Monte Carlo JSON
│   └── blender_surgical_recording.json
├── tests/
│   └── test_surgical_cbf_deepc.py     # Automated pytest suite (PE rank, 0 collisions, gamma monotonicity, MuJoCo render)
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## 5. Quick Start & Reproducibility

```bash
git clone https://github.com/kucukdemiral/surgical-cbf-deepc.git
cd surgical-cbf-deepc
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Run automated verification suite (PE rank, zero collisions, gamma sweep, MuJoCo 3D render)
pytest -v

# 2. Reproduce all 3 cases, gamma-sweep, 50-seed Monte Carlo t-test, plots, MuJoCo 3D GIF & Blender export
python -m src.run_benchmark --mc-runs 50

# 3. (Optional) Re-render the photorealistic endoscopic animation in Blender 4.5 LTS
blender --background --python blender_pipeline/render_surgical_blender.py -- \
  --recording results/blender_surgical_recording.json \
  --out-dir media/blender_frames --stride 5 --width 960 --height 600
python blender_pipeline/compose_blender_showcase.py \
  --recording results/blender_surgical_recording.json \
  --frames-dir media/blender_frames \
  --out-gif media/surgical_blender_endoscopic.gif \
  --out-hero media/surgical_blender_photoreal.png

# 4. (Optional) Recompile standalone TikZ diagrams (requires TeX Live / MacTeX + poppler)
./diagrams/compile_diagrams.sh
```

---

## 6. Citation

If you use this software or methodology in your research, please cite the foundational paper:

```bibtex
@article{erust2026safety,
  author  = {Er{\"u}st, Ali Can and Ta{\c{s}}c{\i}karao{\u{g}}lu, Fatma Y{\i}ld{\i}z and K{\"u}{\c{c}}{\"u}kdemiral, {\.I}brahim Beklan},
  title   = {Safety-critical data-enabled predictive control for wheeled mobile robot},
  journal = {ISA Transactions},
  year    = {2026},
  volume  = {170},
  pages   = {92--101},
  doi     = {10.1016/j.isatra.2026.01.035},
  url     = {https://doi.org/10.1016/j.isatra.2026.01.035}
}
```

---

## License

Released under the [MIT License](LICENSE).
