# Traffic-observation numbers from the TF machine, transcribed by hand: Todo

## Phase 0: Setup and discovery
- [ ] Read plan.md and the Table 3 block in `../cbg-benchmark-paper/sections/rq1_2-accuracy.tex` (§5.6, `tab:rq1-all`). List every traffic-observation number §5.6 quotes, and map each to an existing or a new slug.
- [x] Ask whether the TF machine can push: no. No file leaves it, so its numbers come back by hand (2026-12-04).
- [ ] List the mesh slugs Table 3 needs in `pro-paper.json`, and mark the missing ones.
- [ ] Confirm that `attach_has_x` works per combo, not only for S-P, and that it needs nothing the TF machine lacks.

## Phase 1: Slugs
- [ ] `paper_values/tf.py`:
  - Add `tf.x.acc.{has-x,no-x}.<m>`, `tf.unans.<m>` and `tf.acc.{as-a,as-b,as-c}.<m>`.
  - Add `claim.tf.order-oct-soi`.
  - Re-tag the used TF slugs as `§5.6`.
- [ ] `paper_values/mesh.py`: add the missing Table 3 and §5.6 slugs, e.g. `x.unans.{seen,unseen}.has-x.van`.
- [ ] Unit test: build a fake pro-tf group from fixtures and check that every new slug evaluates.

## Phase 2: Transcription sheet (runs on the TF machine)
- [ ] `paper_values/sheet.py`:
  - Prints a section's slugs from the local `pro-tf.json`, rounded as the paper writes them, with the unrounded value beside each, in Table 3's order.
  - Adds the stamp line: runs, commit, `created_utc`.
  - Applies the confidentiality guard: no TG/site counts, and an allowlist for the safe ints.
- [ ] `create_tf_artifacts.sh`: run `paper_values.generate --group pro-tf`, then `sheet --section §5.6`, in the data-report step, and say what to transcribe.

## Phase 3: Transcribed file and printer (this machine)
- [ ] `scripts/analysis/v5/paper_values/transcribed/pro-tf.yaml`: the schema (stamp plus slugs) and a template listing every §5.6 key, with empty values.
- [ ] Loader: YAML in, the same shape as a `generate` output out, so `render.py --values` and `derived.py` accept it.
- [ ] `paper_values/show.py`:
  - `--check pro-tf` rejects unknown keys and values that don't parse, and lists missing slugs.
  - `--table rq1-all` prints text plus LaTeX rows.
  - `--section` lists slugs with their value and where each came from.
  - Flags a stale transcription, missing slugs and traced runtimes.
- [ ] Test `show` with no transcribed file. Traffic cells must print as missing, not crash.
- [ ] Pre-fill the template with the Nov 3 note values, marked `stamp: nov3-note`, so `show` reproduces today's Table 3 until a real transcription replaces them.

## Phase 4: Verification and hand-off
- [ ] Regenerate the `pro-paper` snapshot on this machine. Check that the Table 3 mesh and LOSO columns match the paper: 74/64/50/49/35, 58/62/50/49/16, and Δ −16/−2/0/0/−19.
- [ ] Run the v5 tests touched (`tests/` for paper_values, groups).
- [ ] Write the recipe into report.md: TF machine, sheet, typed into the YAML, `show --check`.
- [ ] After the author transcribes a fresh sheet: compare it with the Nov 3 note (90/90/89/83/81, has-X 89%, one VP 11%). Report the OCT vs. SOI order and any change.
