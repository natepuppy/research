# Paper outline: The offensive rebound in the 14-second era

Draft, updated 14 Dec 2026 with the preregistered test on the held-out 2024–25 games (`prereg_2425/RESULTS.md`) and two robustness checks on 2025–26 (`code/paper_checks.py`, `results/paper_checks/summary.json`).

## The claim in one sentence

Under the 14-second reset, sending more players to the offensive glass wins a team about 2 points a game, and bigs and forwards do it with no measurable cost in transition defense. Once the ball is back, the gain is kept by shooting quickly rather than resetting the offense. Both results held on 1,074 games set aside before the analysis.

## What is new

1. The first published measurement of crashing's transition cost under the 14-second reset (in force since 2018–19). The published measurements (Wiens et al. 2013; Nylon Calculus 2018) found a trade-off under the old 24-second reset. Teams have since switched to crashing on unpublished data and coaches' word.
2. A 2×2 game between crashing and leaking out. Crashing is better whatever the defense does, in both seasons.
3. The first pricing of what to do after an offensive rebound under the 14-second clock: putback or kick-out three against a reset. It holds within the same rebound situation.
4. Rebounding your own missed free throws as a team trait.
5. Tests written down before looking, run once on a held-out season.

---

## 1. Introduction

- The question coaches argued over for a decade: crash the glass or get back.
- The 2010s answer was get back. Since about 2023 the league has flipped (The Athletic, Dec 2025; The Analyst, Jan 2026), on team data that is not public.
- The rule change in between: since 2018–19 an offensive rebound resets the shot clock to 14, not 24. Every published measurement predates it.
- What this paper does, and the headline numbers.

## 2. Earlier work

- **Measurements that found a trade-off:** Wiens, Balakrishnan, Brooks & Guttag (Sloan 2013), tracking data 2011–12 and 2012–13. Nylon Calculus (2018), regression.
- **Team-level checks that found little:** Grantland "Party Crashers" (2014); Nylon Calculus (2020).
- **Rebounding mechanics:** Maheswaran et al., "Deconstructing the Rebound" (Sloan 2012) and "The Three Dimensions of Rebounding" (Sloan 2014). The Bayesian two-stage rebounding paper (JQAS, 2023–24).
- **The current practice and its evidence:** The Athletic (Dec 2025): Second Spectrum crash rates and the Mazzulla quote. Slappin' Glass (Nov 2026): the transition question is unmeasured.
- **After the offensive rebound:** Cleaning the Glass putback category; NBC Sports and SI (2018) on how often teams shoot inside 14 seconds; the Chinese four-team study on the rule's effects.
- The gap: no published measurement of the cost, or of the shot choice after the rebound, under the current rule.

**To do:** read Wiens et al. in full; confirm which seasons the 2018 and 2020 Nylon Calculus pieces used.

## 3. Data

- **Discovery season, 2025–26:** play-by-play for 1,228 of 1,230 games (246,709 possessions), stats.nba.com through `nba_api`.
- **Held-out season, 2024–25:** the 1,074 games with play-by-play outside a 153-game check sample (1,077 loaded; three lack play-by-play). 214,128 possessions. Not analysed until the preregistered run on 14 Dec 2026.
- **Tracking box scores:** offensive rebound chances per player (a player within 3.5 feet of a rebound); 2,444 team-games in 2025–26, 2,148 held-out.
- Garbage time dropped: last 3 minutes of the 4th or later, or a lead over 20.

## 4. Method

- **The crash measure:** offensive rebound chances per own miss, split by position (big, forward, guard).
- **Identification:** within team, game to game (team fixed effects). Outcomes: net, offensive and defensive rating per 100; opponent fast-break points per 100; the defense's points per possession after its own rebound.
- **Situation after an offensive rebound:** first action classed as putback within 3 seconds, rim shot within 8, kick-out three within 8, other quick two, or reset (more than 8 seconds). Outcome: points for the rest of the possession (`levers.after_oreb`).
- **The 2×2:** the offense's net rating at ±1 standard deviation of its crashing and of the defense's leaking out (`gametheory.crash_game`).
- **Missed free throws:** the shooting team's rebound rate on its last-of-trip misses, split-half stability.
- **Preregistration:** thresholds fixed on 20 Nov 2026 (half the discovery estimate); one look at the held-out games; every test reported.

## 5. Results

### 5.1 Crashing pays

| per extra player near the miss, per 100 | 2025–26 | held-out 2024–25 |
|---|---|---|
| Net rating | +18.1 ± 2.4 (halves +15.6, +20.7) | **+19.1 ± 2.9** (halves +16.4, +22.2) |
| Offensive rating | +17.3 ± 1.7 | +22.6 ± 2.1 |
| Defensive rating (+ is worse) | −0.9 ± 1.8 | +3.5 ± 2.2 |
| Opponent fast-break points | +0.4 ± 1.0 | −0.8 ± 1.2 |

- Preregistered test 1: threshold ≥ +9.0. **Held strongly.**
- A normal game-to-game swing is 0.11–0.13 players per miss: about 2–2.4 points a game, about 5 wins a season.
- A miss that followed an offensive rebound costs no more than any other miss (1.175 against 1.19).

**Who goes, and the transition cost:**

| defensive rating per extra player near the miss | 2025–26 | held-out 2024–25 |
|---|---|---|
| Big | −5.1 ± 2.9 | −2.5 ± 3.1 |
| Forward | +0.7 ± 3.2 | +2.4 ± 3.5 |
| Guard | +3.0 ± 3.6 | **+13.3 ± 3.9** |

- Bigs and forwards: no measurable cost in either season.
- Guards: a cost in the held-out season, none in 2025–26. Report both; the advice is crash with bigs and forwards, and treat guard crashes as unsettled.

### 5.2 The defense cannot answer by leaking out

| offense net rating, per 100 | 2025–26: stays home | 2025–26: leaks out | held-out: stays home | held-out: leaks out |
|---|---|---|---|---|
| Offense crashes | +1.1 | +3.7 | +1.7 | +1.6 |
| Offense holds back | −2.6 | −2.2 | −1.5 | −1.8 |

- Crashing is better whatever the defense does, in both seasons (G1 held).
- Staying home was better for the defense in 2025–26. Held-out, leaking out was very slightly better (+0.1 and +0.25 per 100, G2 did not hold). Leaking out neither pays nor costs.
- The defense's points after its own rebound do not move with the offense's crashing: +0.006 ± 0.007 (2025–26), +0.003 ± 0.005 (held-out; G3 held).
- Break-even: the defense would need 0.089 more on every defensive rebound and pushing gains 0.055 (2025–26); held-out 0.059 against 0.039.

### 5.3 After the rebound, shoot

| first action after an offensive rebound | 2025–26 | held-out 2024–25 | share (held-out) |
|---|---|---|---|
| Putback within 3 seconds | 1.52 | 1.49 | 26% |
| Rim shot within 8 seconds | 1.50 | 1.49 | 4% |
| Kick-out three within 8 seconds | 1.36 | 1.36 | 19% |
| Quick floater or mid-range two | 1.17 | 1.13 | 9% |
| Reset, more than 8 seconds | 1.17 | 1.18 | 10% |

- Preregistered test 3, kick-out three minus reset: +0.19 (2025–26), **+0.18 ± 0.03** held-out. Threshold ≥ +0.10. **Held strongly.**
- **Within the same situation (2025–26):**
  - Resets follow team rebounds far more often than other choices do: 45% of resets, against 18% of kick-outs and 2% of putbacks. So the situation does differ.
  - Holding fixed miss distance, rebounder position or team rebound, time, score, period and team, the kick-out three beats a reset by **+0.18 ± 0.03**, against +0.19 raw.
  - On a player rebound of a two-point miss alone, the gap is **+0.20 ± 0.05**.
  - The gap is the choice, not the situation.
- Trips whose first action came 12–16 seconds after the rebound score 0.96 (2025–26) and 0.95 (held-out). That includes turnovers and trips to the line; resets that end in a shot score 1.04.
- Team reset rates (2025–26): Charlotte 15%, Golden State and Boston 13%; Washington 5%.

### 5.4 The missed free throw is the cheapest crash

- The shooting team rebounds 13.6% of its own last-of-trip misses (2025–26), 13.2% held-out.
- A team trait: split-half 0.69 (2025–26) and 0.61 (held-out); season to season r = 0.50 across the 30 teams. Teams move: Charlotte 27% to 20%, New Orleans 7% to 16%.
- 8% to 26% is worth about 0.45 points a game, with no transition cost (−0.05 ± 0.05).
- Part of the same habit as 5.1: do not add the two.

### 5.5 Is the crash effect partly the bounce? (robustness, 2025–26)

The crash measure counts players near the ball *where it comes down*, so a miss that happens to bounce toward the offense raises both the measure and the rebounds.

| net rating per extra player per miss | estimate |
|---|---|
| Published specification | +18.1 ± 2.4 |
| Holding fixed the kind of miss (three share, rim share, distance) | +17.8 ± 2.4 |
| Also holding fixed defenders near the ball | +23.7 ± 2.9 |
| **The team's crashing in its previous five games as the instrument** | **+13.5 ± 7.4** (reduced form +7.7 ± 4.2) |
| Ordinary estimate on the same games | +19.7 ± 2.6 |

- The previous five games cannot contain this game's bounces or respond to this game's score. The first stage is strong (F = 292).
- On that habit-only variation:
  - Offensive rating: +14.2 ± 5.2.
  - Defensive rating: +0.7 ± 5.4, no cost.
  - Offensive rebound rate: +0.10 ± 0.03, against +0.25 ordinary.
- **Read:** part of the game-to-game estimate is the bounce. The habit of crashing still pays, at roughly two-thirds the size, and less precisely. Report +13.5 as the conservative number and the ordinary +18 to +19 as the upper end.
- The instrument also moves with anything that drifts over a season (health, rotation, schedule), so it is a check, not proof.

### 5.6 Preregistered verdicts

- Paper tests: 1 (crash) held strongly; 3 (no reset) held strongly; G1 held; G2 did not hold, by a hair; G3 held.
- The other preregistered tests (pushing, two-for-one, late free throws, cold off the bench, foul trouble, hot hand) go in an appendix table from `prereg_2425/RESULTS.md`, failures included.

## 6. Why don't teams already crash more?

- Theory says every offense should crash, and the league is moving that way.
- The guard-crash result is a candidate cost: guards are the ones who would otherwise get back.
- Other possible costs outside these numbers: fouls, legs over a season, injury.
- The 2013 cost may have been real under the 24-second reset and gone since.

## 7. Limits

- **Not a decision a coach made.** The variation is game to game within a team. The previous-five-games check removes this game's bounces and score from the estimate, but not drift over a season.
- **The measure is not the 2013 measure.** Players within 3.5 feet of the rebound (NBA tracking box) is not crash-or-retreat at the moment of the shot (Wiens et al.).
- **Game-level, not possession-level,** for the crash estimate.
- **"No measurable cost" is not "zero cost".** Held-out, the overall defensive estimate is +3.5 ± 2.2, and guards +13.3 ± 3.9. The claim is about bigs and forwards.
- **5.3 is observational:** the situation controls cover what play-by-play can see, not defender positions.
- **One discovery season** among a few hundred things checked; the held-out test answers this for tests 1 and 3.

## 8. Conclusion

- Crash with bigs and forwards, and when the ball comes back, shoot.
- The trade-off the 2010s game was built around is not there for bigs and forwards under the current rule; for guards it may be.

---

## Figures and tables

1. The 2×2 game, both seasons (5.2).
2. Net rating against crashers per miss, within team, both seasons (5.1).
3. Defensive rating by crasher position, both seasons (5.1).
4. Points by first action after an offensive rebound, both seasons (5.3).
5. The robustness ladder (5.5).
6. Team rates: crashers per miss, reset share, missed-free-throw rebound rate.
7. Preregistered verdicts (5.6 and appendix).

## Before writing

1. Read Wiens et al. in full; check the Nylon Calculus seasons.
2. Decide with Professor Archibald how to present the guard-crash result and the +13.5 conservative estimate.
3. Decide the venue: Sloan research paper competition, Journal of Quantitative Analysis in Sports, Journal of Sports Analytics, or Journal of Sports Economics.
4. 2026–27 interim look allowed at 615 games (about February); full test after the season.
