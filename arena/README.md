# Testing arena

A fixed table of strong bots with deliberately different strategic ideas, for
measuring `fullhouse_bot` against more than one opponent style. Every match
seats the same bots on the same seeded deals, so comparisons inside a run are
perfectly paired — differences are skill/style, not card luck.

## The archetypes

All three are frozen forks of the range-aware rebuild, amplified along one
strategic dimension each:

| Bot | Idea | What it does differently |
|---|---|---|
| `reader` | Adaptation-first hand reader | Forms confident opponent reads twice as fast (6 actions vs 12), classifies maniacs more readily, and exploits reads harder — thinner value and bigger sizing vs calling stations, heavier bluffing vs folders |
| `aggro` | Relentless pressure | Value-bets and raises thinner (0.55/0.64 vs 0.60/0.70), continuation-bets bigger (0.58 pot vs 0.42), semi-bluffs and bluffs far more often |
| `rock` | Defence-first honesty | Strict value thresholds (0.65/0.76), almost never bluffs (35% of baseline frequency), pot-controls medium hands |

They are snapshots, not living bots: when `fullhouse_bot` improves, decide
deliberately whether to re-sync the archetypes or keep them frozen as a stable
measuring stick.

## Running

```bash
# 100 seeded matches, seats rotating, table = your bot + 3 archetypes + 2 rotating reference bots
python arena/run_arena.py --seeds 100 --start 9000 --out results.json

# test a candidate version instead of the shipped bot
python arena/run_arena.py --hero /path/to/candidate/bot.py --seeds 100

# add downloaded competition bots into the rotation seats
python arena/run_arena.py --pool /path/to/pool/dir --seeds 100
```

Output: per-bot mean chip delta per match, bust rate, first-place rate, error
count. The JSON has per-match detail for deeper analysis.

## Interpreting

- `HERO` should finish first by mean against this table. If an archetype beats
  it consistently, the archetype's dimension is a leak: e.g. `aggro` winning
  means hero folds too much to pressure; `rock` winning means hero pays off too
  much; `reader` winning means hero adapts too slowly.
- Single matches are meaningless (heavy-tailed ±60k swings). Use 100+ seeds and
  look at the sign balance of per-match differences, not just the mean.
- Matches are not exactly reproducible across runs: bots use time-budgeted
  Monte Carlo, so borderline decisions flip. Compare within a run, not across.
