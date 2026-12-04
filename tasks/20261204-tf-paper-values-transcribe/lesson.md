# Traffic-observation numbers from the TF machine, transcribed by hand: Lessons

## 2026-12-04

- **A values file that never leaves its machine is no source.** `paper_values` could already build `pro-tf.json`, but the file sat in gitignored `outputs/` on the TF machine. So the paper's traffic numbers trace back only to a hand-written note. Any number produced on another machine needs a tracked home on this machine before the paper quotes it.
- **No file may leave the TF machine (2026-12-04).** Not even aggregates as a file, so git push and scp are both out. Numbers come back only by hand. Design for that: a short sheet on the TF machine's screen, a tracked transcription file here, and a validator in between.
