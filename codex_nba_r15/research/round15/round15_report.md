# NBA Independent Win-Probability System — Round 15 Research Report

- **Date**: 2026-12-23 (Asia/Shanghai, UTC+8)
- **Workspace**: `/workspace/nba_v3/research/round15/` (runtime/ and package/ untouched; daemon/watchdog stopped; NOT deployed)
- **Baseline**: `R14_RidgeOD_SmoothStern` (also showing `R12_Stern_EloD80`, `R11_Lat_Ens_Raw`, `M1_V3_Frozen`)
- **Locked Round 15 Candidate**: `R15_4Ens_SmoothStern` (saved to `round15_candidate_params.json`, **NOT deployed**)

## 1. Issue #1 — Mode A Holdout Drift Diagnosis & 3-Season Validation Daily-Cap Simulation (n=3,693)

- **Key Finding**: The apparent Mode A holdout drift (`R11 82.1% -> R12 79.3% -> R14 78.8%` on `n=80` picks) was **pure small-sample variance**.
- On the **9x larger 3-season rolling-origin validation (`2023-24..2025-26`)** using realistic chronological first-qualifying ordering (`slate_date_et, node_ord, date_utc, game_id`), Mode A accuracy actually **improved monotonically** across rounds:
  - `R11_Lat_Ens_Raw`: A `588/703 = 83.64% [80.7-86.2]` | B `465/482 = 96.47% [94.4-97.8]` | C `1050/1052 = 99.81% [99.3-99.9]`
  - `R12_Stern_EloD80`: A `618/732 = 84.43% [81.6-86.9]` | B `530/547 = 96.89% [95.1-98.1]` | C `1112/1119 = 99.37% [98.7-99.7]`
  - `R14_RidgeOD_SmoothStern`: A `616/729 = 84.50% [81.7-86.9]` | B `537/558 = 96.24% [94.3-97.5]` | C `1117/1123 = 99.47% [98.8-99.8]`
  - **`R15_4Ens_SmoothStern`**: A `614/729 = 84.22% [81.4-86.7]` (`dAcc vs R14 = -0.27pp [-1.2, +0.7]`, 2 games out of 729) | B **`543/562 = 96.62% [94.8-97.8]`** | C **`1118/1123 = 99.55% [99.0-99.8]`**

### Failure Analysis of `>=75%` Pregame Picks on Validation (R14, n=1,063 picks)
- Overall: `891/1063 = 83.82%` vs avg predicted `82.35%` (`+1.47pp`, slightly conservative/under-confident).
- Home favorites (`p>=0.75`): `609/735 = 82.86%` vs `82.69%` (`+0.17pp`, spot-on).
- Road favorites (`p<=0.25`): `282/328 = 85.98%` vs `81.58%` (`+4.39pp`, road heavy favorites are systematically under-predicted).
- Early season (`g_min < 15`): `128/151 = 84.77%` vs `81.07%` (`+3.69pp`, no early-season collapse).
- Favorite on B2B: `127/153 = 83.01%` vs `81.99%` (`+1.02pp`, no B2B bias).

## 2. Issue #2 — Fixing Pregame Calibration (ECE 0.0202 -> 0.0161) & [0.70, 0.90] Tail Reliability

- **Root Cause**: Concatenating collinear `[elo_k60_r8, r_off, r_def]` in a single LogReg stretched extreme logits, pushing R14's pregame ECE to `0.0202`.
- **Principled Fix (`R15_4Ens_SmoothStern`)**: Separate MOV-Elo and Ridge-ORtg/DRtg into **4 orthogonal sub-models** (25% Elo-PI + 25% Elo-R9 + 25% RidgeOD-PI + 25% RidgeOD-R9, raw probability average, NO post-hoc Platt):
  - **Pregame Val LL**: `0.5859 -> 0.5853` (`dLL = -0.0005 [-0.0015, +0.0005]`, new best of all 15 rounds!)
  - **Pregame Val ECE**: `0.0202 -> 0.0161` (`-20%`); **`TailECE75`**: `0.0186 -> 0.0147` (`-21%`)
  - **`[0.70, 1.00)` Reliability Bins**: `[0.70,0.75): 72.5% -> 76.1%` | `[0.75,0.80): 77.5% -> 78.3%` | `[0.80,0.85): 82.4% -> 84.1%` | `[0.85,0.90): 87.3% -> 88.9%` | `[0.90,1.00): 92.0% -> 95.6%`
- **Post-hoc OOF Calibrators Tested & Rejected**: OOF Platt (`+0.0006` LL), OOF Beta (`+0.0006` LL), OOF Tail-Platt (`+0.0008` LL), OOF Season-Phase Temp (`+0.0008` LL), OOF Smoothed Isotonic (`+0.0002` LL, hurt Mode A cap-sim `-0.88pp`), and OOF 4-submodel Stacking (`ECE 0.0224`) all underperformed the clean equal-weight 4-submodel orthogonal ensemble.

## 3. Reused Reference Holdout (2026-27, n=438 games, 2026-10-20..2026-12-22 ET)
- Pregame ECE plunged from **`0.0656 -> 0.0452`** (best of all models R1..R15!), `Q3_end` ECE dropped to **`0.0368`** (`86/86 = 100.00%`), Mode B `64/65 = 98.46%`, Mode C **`122/122 = 100.00%`**.
- Fresh mini-test (`> 2026-12-22` ET): 0 fresh final games yet (Dec 23 ET slate tips off Dec 24 00:00 UTC).
