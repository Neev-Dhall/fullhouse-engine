# Day-1 recalibration pipeline

The qualifier publishes day-1 hand histories and allows **one bot update**
before the finals. This pipeline turns those histories into calibration
decisions in under an hour:

```
python recalib/run_recalib.py <histories_dir> --out report.md
```

## What it does

1. **Ingests** every hand-history JSON under the directory. The real download
   format is unknown in advance, so ingestion is adapter-based and skips
   unrecognized files rather than dying. Add new adapters in `ingest.py` on
   the day if needed — each adapter is ~40 lines.
2. **Measures** actual pool behavior: per-bot aggression/raise-freq/fold-to-bet,
   archetype distribution, big-bet composition at showdown (strong/thin/weak),
   sizing distributions by street, fold-to-big-bet.
3. **Compares** measurements against the shipped bot's hardcoded assumptions
   (read live from `bots/fullhouse_bot/bot.py`) and emits a calibration report
   with drift verdicts and suggested actions.

## Day-1 runbook

1. Download the hand histories into a directory, e.g. `~/day1/`.
2. `python recalib/run_recalib.py ~/day1 --out report.md` — read the report.
3. **Do not patch blind.** Every prior round of this project has shown that
   "correct" calibrations can still regress — the bot's parameters are jointly
   tuned and encode survival-weighted play. For each suggested change:
   - apply it to a copy of the bot (`cp -r bots/fullhouse_bot /tmp/candidate`)
   - validate with the paired bench (identical deals, rotating seats):
     ```
     python recalib/paired_bench.py bots/fullhouse_bot /tmp/candidate \
         --pool /path/to/opponent_pool --anchor londrwus --seeds 200
     ```
     plus the archetype arena: `python arena/run_arena.py --seeds 100`
   - ship only changes positive in both. Note the paired bench keys results
     by directory basename — give candidates distinct directory names.
4. Prioritize **surprise** findings over small drifts: if the real pool behaves
   very differently from the public pool (e.g. far more bluffing, far more
   maniacs), those are the high-value patches. Sub-5% drifts are noise and
   not worth risking a joint-calibration regression in the one allowed patch.
5. Update the bot, run `python sandbox/validator.py bots/fullhouse_bot` and
   the test suite, then submit within the window.

## Interpretation notes

- **Big-bet composition** uses showdown hands only unless the export includes
  all hole cards. Showdown sampling overstates strong hands — treat the
  weak/bluff share as a lower bound.
- **Fold-to-big-bet** drives bluff-frequency calibration. The shipped
  frequencies were tuned against a pool folding roughly half the time. If the
  real pool folds much more, bluffing becomes profitable; much less, cut it.
- **Priors** matter most in the first 10-20 hands of each match. Note the
  paradox documented in this project's history: passive priors implement
  correct early-match caution in an elimination format, so even a measured
  drift here may not be worth "fixing" — validate before believing it.

## Files

- `ingest.py` — format adapters → normalized hand data
- `measure.py` — pool behavior measurements
- `report.py` — calibration comparison and report rendering
- `run_recalib.py` — CLI entry point
- `paired_bench.py` — paired-seed validation harness for candidate patches
- `test_recalib.py` — self-test on synthetic data
