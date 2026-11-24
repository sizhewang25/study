# Verify the "ingress point explains CBG" §5 flow — Lessons

## 2026-11-04

- **`status.solved_mask` counts S-P's `BASELINE` status as unsolved.**
  - With it, S-P scores 0% everywhere.
  - For S-P use `status in {SUCCESS, BASELINE}`, and AND that with `cell_label == "correct"`
    so that VAN's `FALLBACK` is not credited.
- **The per-TG point scatter (min RTT vs nearest-VP distance) is the wrong test for "less
  indirect routing".**
  - Across TGs, has-X even correlates negatively.
  - Routing shows up per TG instead: the nearest VP's RTT inflation over the 2/3 c floor is
    6.3× higher on no-X at about the same proximity.
- **Learned LTDs (VAN, OCT, SPO) all put the upper bound at about 0.6–0.7× SOI's 2/3 c bound.**
  - "Skewed toward 2/3 c" does not describe VAN.
  - Compare the lower bound and the annulus width instead.
