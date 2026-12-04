# Traffic-observation numbers from the TF machine, transcribed by hand: Report

> **Revised 2026-12-04 (author): no paper slugs for now.** The TF machine runs
> `scripts/analysis/v5/run_tf.sh`, which re-times the TF runs, builds the artifacts and ends
> with `scripts/analysis/v5/tf_export.py`. That exporter writes
> `outputs/analysis/v5/_cross/paper/pro-tf/tf_export.{json,txt}` and prints the sheet. The
> author reads the sheet off the screen. Phases 1–3 below (slugs, sheet.py, show.py) are on hold.

**Status**: In Progress
**Created**: 2026-12-04
**Last Updated**: 2026-12-04

## Summary

Not started. Paper §5.6 and Table 3 were written on 2026-12-04.
- **Mesh and LOSO columns:** from nov16 §8, and checked against the current `loso_delta` CSVs.
- **Traffic-observation column:** from `notes/2026-11-03-tf-single-vp-findings.md` only. Nothing on this machine can check it.

## Findings

### Table 3 as the paper has it (2026-12-04)

| Method | Site census, covered | Traffic obs., covered | Site census, uncovered | Δ (pp) | Source of the traffic value |
|---|---|---|---|---|---|
| OCT | 74 | 90 | 58 | −16 | Nov 3 note |
| SPO | 64 | 81 | 62 | −2 | Nov 3 note |
| SOI | 50 | 90 | 50 | 0 | Nov 3 note |
| S-P | 49 | 89 | 49 | 0 | Nov 3 note |
| VAN | 35 | 83 (6% unanswered) | 16 | −19 | Nov 3 note |
| Has-X share | 53 | 89 | 53 | | Nov 3 note |

Other §5.6 numbers from this machine (`loso_delta.by_has_x.csv`, pooled):
- **OCT:** no-X 50 → 22%, has-X 95 → 91%, median error 7.6 → 26.9 (×10⁻³), against S-P's 26.4.
- **VAN:** has-X 53 → 17%, and its has-X unanswered share 41 → 78%.

### Recipe (no file leaves the TF machine)

<To be filled.>

## Conclusions

<To be filled.>
