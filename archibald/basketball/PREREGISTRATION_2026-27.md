# Predictions written down before looking: 2026–27, and the unseen part of 2024–25

Written 20 Nov 2026.

Everything in `FINDINGS.md` was found on the 2025–26 season, with a 153-game sample of 2024–25 as a check. A pattern found by searching one season can be luck. This file fixes, in advance, what each finding predicts for games nobody here has looked at, and what counts as holding up.

## What has and has not been looked at

- 2026–27: nothing. No 2026–27 game is in the database as of today (schemas are `league`, `games`, `s2425`).
- 2024–25: 153 games and the full-season team tables have been used. The other 1,077 games started downloading today and have not been analysed. They count as a second unseen sample. The one exception is Houston's free throws, where last season's full team logs were already used (test 6 is marked).

## Rules

1. Same code, same definitions, same garbage-time filter (last 3 minutes of the 4th or later, or a lead over 20, dropped). The scripts as of today:

| file | sha256, first 16 |
|---|---|
| `code/scoreboard.py` | `0e97dd8e984a8bd9` |
| `code/levers.py` | `1045c30f8f75bce0` |
| `code/more.py` | `82630cc2cf6eeff3` |
| `code/more2.py` | `9e9a5d43988f2c6f` |
| `code/more3.py` | `f138e51205351218` |
| `code/act.py` | `eaf63e11fd3a315d` |
| `code/unset.py` | `5852ddc72122912d` |
| `code/early_shots.py` | `1e8b0d6f27f77119` |
| `code/matchup_patterns.py` | `b5558f05006037cd` |
| `code/xbase.py` | `cd428bcd90ee3d12` |
| `code/exploit1.py` | `e17fd5d9c2c0cd74` |
| `code/exploit2.py` | `b305e7d7f62307b1` |
| `code/exploit3.py` | `f8fec568a2f06747` |
| `code/gametheory.py` | `c742804a32858a40` |

   The only allowed change is the schema name and season string. Any other change is listed in the results with the reason.

2. One look per sample. 2024–25: when the download finishes, on the 1,077 games outside the 153-game sample. 2026–27: after the last regular-season game. An interim look at 2026–27 once 615 games are in is allowed, is labelled interim, and changes none of the thresholds.

3. Verdicts, for the ten primary tests:
   - **Held**: the estimate has the predicted sign and is at least the threshold below (half of the 2025–26 estimate unless stated).
   - **Held strongly**: held, and the 95% interval excludes zero.
   - **Did not hold**: wrong sign, or less than a quarter of the 2025–26 estimate.
   - **Unclear**: anything in between.

4. Every test is reported, including the ones that fail. The ten primary tests are fixed here. Nothing is added to the list after the data is seen; anything new found in those seasons is a new finding that needs its own later test.

5. Expected shrinkage. These ten were the best of a few hundred things checked, so the true sizes are probably smaller than the 2025–26 estimates. That is why the threshold is half.

## Primary tests

| # | finding | definition (as coded) | 2025–26 | threshold to hold |
|---|---|---|---|---|
| 1 | Crash the glass | Within team, net rating per 100 for one extra body per miss within 3.5 feet (`levers.crash`, tracking box) | +18.1 ± 2.4 | ≥ +9.0 |
| 2a | Push after a steal | Points per possession, first action within 8 seconds minus later, possessions starting with a steal (`act.decision_rule`, `early_shots.py`) | +0.21 | ≥ +0.10 |
| 2b | Do not push after they score | Same, possessions after a made basket | −0.12 | ≤ −0.06 |
| 3 | No reset after your own rebound | Rest-of-possession points: kick-out three within 8 seconds minus reset after 8 seconds (`levers.after_oreb`) | +0.19 (1.36 vs 1.17) | ≥ +0.10 |
| 4 | Two-for-one | Possessions starting 28–36 seconds left, quarters 1–3: own points minus opponent's for the rest of the quarter, quick minus held (`levers.two_for_one`) | +0.25 ± 0.09 | ≥ +0.12 |
| 5 | Late free throws | Last 30 seconds of the 4th or overtime, score within 3, each attempt minus the same shooter's rate on his other free throws (20 or more) (`more2.clutch_ft`) | about −9.8 (−10.2 ± 2.2 under 10 s; −9.1 ± 2.7 at 10–30 s) | ≤ −5.0 |
| 6 | Houston's visitors at the line | Visiting free throws in Houston minus the same shooter's rate elsewhere (30 or more elsewhere) (`exploit3.arena_ft`). 2026–27 only; 2024–25 is already used. | −4.9 ± 1.5 | ≤ −2.5, and Houston among the five lowest arenas |
| 7a | Cold off the bench, free throws | First two minutes after checking in, against own rate, inside first-of-two and second-of-two (`exploit2.cold_tired`) | −2.2 ± 0.6 | ≤ −1.1 |
| 7b | Cold off the bench, threes | First 45 seconds after checking in | −2.6 ± 0.8 | ≤ −1.3 |
| 8 | Tougher defender on a star | Per standard deviation of "holds scorers below their rate", scorer and defender's club fixed (`gametheory.star_equilibrium`) | attempts −0.021 ± 0.002; points per shot +0.005 ± 0.020; team −0.006 ± 0.007 | attempts ≤ −0.010, and points per shot inside ±0.04, and team points inside ±0.02 |
| 9 | Foul trouble | Same player, same quarter, other games (`exploit2.foul_trouble`) | his foul rate −60%; opponent's points −0.003 ± 0.011 | foul rate down at least 30%, and opponent's points inside ±0.025 |
| 10 | No hot hand | Three after two straight makes minus the shooter's rate on his other threes, streak shots left out (`gametheory.hot_hand_response`) | −1.9 ± 0.5 | ≤ +0.5 (no hot hand). The −1.9 itself is not predicted to repeat; last season's sample was +0.5 ± 1.7. |

Power. A full season gives roughly the 2025–26 standard errors. Tests 1, 2, 5, 7, 8, 9 and 10 can be settled by one season. Tests 4 and 6 have standard errors more than a third of the estimate, so one season can leave them unclear; two seasons together will not.

## Game-theory predictions (secondary)

| # | prediction | definition | 2025–26 | holds if |
|---|---|---|---|---|
| G1 | Crashing is best whatever the defense does | 2×2 at ±1 standard deviation, offense's net rating (`gametheory.crash_game`) | crash better in both columns (+3.7, +5.9) | crash better in both columns |
| G2 | Staying home is best for the defense | Same table | leaking worse in both rows (−2.6, −0.4) | leaking not better in either row |
| G3 | The leak-out does not pay | Defense's points per possession after its rebound, per standard deviation of the offense's crashing | +0.006 ± 0.007 | inside ±0.02 |
| G4 | A three is never worth passing up to run more offense | Three taken minus the value of waiting, in each 3-second window from 6 to 21 seconds (`gametheory.shot_timing`) | +0.15 to +0.31 | ≥ +0.08 in all five windows |
| G5 | The long two is the marginal shot | Two from outside 4 feet minus waiting, 12 to 21 seconds | +0.05 to +0.10 | inside −0.05 to +0.15 in all three windows |
| G6 | Teams down 1–3 start fouling between 30 and 20 seconds | Share of the leader's possessions fouled inside 6 seconds | 36% at 20–30 s, 8% at 30–45 s | 20–55% at 20–30 s, under 20% at 30–45 s |
| G7 | Down three, the three rarely goes in | Threes by a team down three in the last 24 seconds | 17.6% (102) | under 28% |
| G8 | A good defender on a role player helps the offense | Role players, team points per standard deviation, as in test 8 | +0.023 ± 0.009 | above 0 |
| G9 | A star guarded by a defender usually used on lower scorers | Team points per standard deviation of "guards lower scorers" | +0.037 ± 0.008 | ≥ +0.018 |

## Predicted to stay empty

These were dead ends. A dead end that comes alive in a new season is as informative as a finding that dies, so they are fixed here too.

- A defense's points allowed in one situation, beyond its overall defense, does not carry to left-out games: carry-over under 0.35 for after steals, in transition, and at the rim (`exploit3.py`).
- Strength against the matching weakness: every interaction term inside two standard errors of zero.
- Plays after a team's own timeout score no more than other dead-ball starts (1.08 against 1.13).
- Arenas other than Houston: even-odd correlation of the visitor free-throw gap under 0.4.
- Icing the shooter: inside ±3 points.
- A defender in foul trouble is not worth attacking: opponent's points inside ±0.025 (same as test 9).
- The first possession of a quarter scores at least 0.03 less than other dead-ball starts (this one is predicted to stay real: 1.02 to 1.09 against 1.13).

## Results

### 2024–25 unseen games (run 14 Dec 2026)

1,074 games with play-by-play (1,077 loaded; three have no play-by-play). Full report, every deviation from the procedure and every file: `prereg_2425/RESULTS.md`.

| # | verdict | held-out 2024–25 |
|---|---|---|
| 1 Crash | Held strongly | +19.1 ± 2.9 |
| 2a Push after a steal | Held strongly | +0.23 ± 0.02 |
| 2b No push after a make | Held strongly | −0.15 ± 0.02 |
| 3 No reset | Held strongly | +0.18 ± 0.03 |
| 4 Two-for-one | Held strongly | +0.40 ± 0.09 |
| 5 Late free throws | Held strongly as coded (−9.2 ± 1.8); Unclear corrected (−4.3 ± 1.5) | The coded version reads the score after the shot and is biased; corrected 2025–26 is −5.3 ± 1.9 |
| 6 Houston | Not run | 2026–27 only |
| 7a Cold, free throws | Held | −1.2 ± 0.6 |
| 7b Cold, threes | Held strongly | −3.3 ± 0.9 |
| 8 Star and defender | Could not run | No 2024–25 matchup data |
| 9 Foul trouble | Did not hold | Foul rate −46% (part held); opponent's points +0.046 ± 0.013 (failed) |
| 10 No hot hand | Held | −2.0 ± 0.6 |

Game theory: G1, G3–G7 held; G2 did not hold (leaking out very slightly better for the defense, +0.1 and +0.25 per 100); G8, G9 could not run. Predicted-empty: all stayed empty except attacking a defender in foul trouble (test 9); the first possession of a quarter held (−0.10).

### 2026–27

After the season. Test 5 should be run in both forms (score after the shot, as coded; score before the shot, corrected) and both reported.
