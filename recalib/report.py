"""Compare measured pool behavior against the shipped bot's hardcoded
assumptions and emit a calibration report with recommended patch values.

The bot's assumptions are read from its source where practical so the report
always reflects what is actually shipped; assumptions embedded in formulas
are mirrored here and cross-checked against the source text.
"""

import re


def read_bot_constants(bot_path):
    src = open(bot_path).read()
    consts = {}
    for name in ("VALUE_TH", "RAISE_TH", "CBET_SIZE", "BLUFF_FREQ_HU",
                 "BLUFF_FREQ_MW", "COMMIT_FRAC", "STACKOFF_FRAC",
                 "ONEPAIR_COMMIT_CAP", "OPEN_THRESH", "OPEN_SIZE_BB"):
        m = re.search(r"^%s\s*=\s*([0-9.]+)" % name, src, re.M)
        if m:
            consts[name] = float(m.group(1))
    # embedded priors: profile_scalars fallback and Beta pseudocounts
    m = re.search(r"return\s+([0-9.]+),\s*([0-9.]+),\s*([0-9.]+),\s*0", src)
    if m:
        consts["PRIOR_AGGR"], consts["PRIOR_RF"], consts["PRIOR_FTB"] = map(float, m.groups())
    return consts


def severity(delta, scale):
    """How far the measurement is from the assumption, in units of a
    meaningful step for that quantity."""
    d = abs(delta)
    if d < scale:
        return "ok"
    if d < 2 * scale:
        return "drift"
    return "MISCALIBRATED"


def build_report(meas, consts):
    lines = []
    lines.append("# Day-1 pool recalibration report")
    lines.append("")
    lines.append("Hands analyzed: %d" % meas["n_hands"])
    pool = meas.get("pool") or {}
    lines.append("Bots measured: %s" % pool.get("bots", "?"))
    lines.append("")

    rows = []

    # --- priors vs measured pool means
    if pool:
        for key, label, scale in (("aggression", "pool aggression", 0.06),
                                  ("raise_freq", "pool raise freq", 0.05),
                                  ("ftb", "pool fold-to-bet", 0.06)):
            assumed = consts.get("PRIOR_" + {"aggression": "AGGR", "raise_freq": "RF", "ftb": "FTB"}[key])
            measured = pool[key]
            sev = severity(measured - (assumed or 0), scale)
            rows.append((label, assumed, measured, sev,
                         "update profile_scalars priors to measured pool means" if sev != "ok" else ""))

    # --- archetype distribution
    arch = meas.get("archetypes") or {}
    total = sum(arch.values()) or 1
    lines.append("## Archetype distribution of the pool")
    lines.append("")
    lines.append("| archetype | share |")
    lines.append("|---|---|")
    for k in ("maniac", "station", "balanced", "nit"):
        lines.append("| %s | %.0f%% |" % (k, 100.0 * arch.get(k, 0) / total))
    lines.append("")

    # --- big-bet composition
    comp = meas.get("bigbet_composition") or {}
    if "overall" in comp and comp.get("n", 0) >= 30:
        o = comp["overall"]
        lines.append("## Big-bet composition at showdown (n=%d)" % comp["n"])
        lines.append("")
        lines.append("Caveat: showdown-only sampling overstates strong hands — bluffs and")
        lines.append("thin bets that got everyone to fold never appear here. Treat the weak")
        lines.append("share as a lower bound.")
        lines.append("")
        lines.append("| bucket | measured | bot assumption |")
        lines.append("|---|---|---|")
        lines.append("| strong | %.0f%% | ~60%% |" % (100 * o["strong"]))
        lines.append("| thin value | %.0f%% | ~30%% |" % (100 * o["thin"]))
        lines.append("| weak/bluff | %.0f%% | ~10%% |" % (100 * o["weak"]))
        lines.append("")
        if comp.get("n_scary", 0) >= 20:
            s = comp["scary"]
            lines.append("Scary boards (n=%d): strong %.0f%%, thin %.0f%%, weak %.0f%%"
                         % (comp["n_scary"], 100 * s["strong"], 100 * s["thin"], 100 * s["weak"]))
            lines.append("")
        thin_shift = o["thin"] - 0.30
        if abs(thin_shift) > 0.08:
            direction = "increase" if thin_shift > 0 else "decrease"
            rows.append(("thin-value share of big bets", 0.30, o["thin"],
                         "drift" if abs(thin_shift) < 0.15 else "MISCALIBRATED",
                         "%s thin weighting in villain-range construction" % direction))

    # --- sizing
    sizing = meas.get("sizing") or {}
    if sizing:
        lines.append("## Pool bet sizing (bet/pot by street)")
        lines.append("")
        lines.append("| street | mean | median | n |")
        lines.append("|---|---|---|---|")
        for st in ("flop", "turn", "river"):
            if st in sizing:
                s = sizing[st]
                lines.append("| %s | %.2f | %.2f | %d |" % (st, s["mean"], s["median"], s["n"]))
        lines.append("")

    # --- fold-to-bigbet vs bluff frequencies
    fb = meas.get("fold_to_bigbet") or {}
    if fb.get("n", 0) >= 100:
        lines.append("## Fold-to-big-bet: %.0f%% (n=%d)" % (100 * fb["ftb_bigbet"], fb["n"]))
        lines.append("")
        hu = consts.get("BLUFF_FREQ_HU")
        if hu is not None:
            # bluff EV scales with fold frequency; flag if pool folds far
            # more or less than the calibration data implied (~50%)
            if fb["ftb_bigbet"] < 0.40:
                rows.append(("fold-to-big-bet", 0.50, fb["ftb_bigbet"], "drift",
                             "pool calls too much — cut BLUFF_FREQ_HU/MW"))
            elif fb["ftb_bigbet"] > 0.62:
                rows.append(("fold-to-big-bet", 0.50, fb["ftb_bigbet"], "drift",
                             "pool over-folds — raise BLUFF_FREQ_HU/MW"))

    # --- calibration table
    lines.append("## Calibration summary")
    lines.append("")
    lines.append("| quantity | bot assumes | measured | verdict | suggested action |")
    lines.append("|---|---|---|---|---|")
    if not rows:
        lines.append("| — | — | — | all within tolerance | no patch recommended |")
    for label, assumed, measured, sev, action in rows:
        lines.append("| %s | %s | %s | %s | %s |" % (
            label,
            ("%.2f" % assumed) if isinstance(assumed, float) else assumed,
            ("%.2f" % measured) if isinstance(measured, float) else measured,
            sev, action or "—"))
    lines.append("")
    return "\n".join(lines), rows
