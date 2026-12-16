# Preregistered test: the held-out 2024–25 games

Run 14 Dec 2026, against `PREREGISTRATION_2026-27.md` (written 20 Nov 2026). One look, as the preregistration requires. Every test is reported, including the ones that failed or could not run.

## Sample

- **1,074 games** with play-by-play: every 2024–25 regular-season game outside the 153-game sample in `results/exploit/s2425_sample_153_game_ids.txt`.
- The count question: 1,077 held-out games are loaded (1,230 − 153); three of them have box scores but no play-by-play. `FINDINGS.md` (1,074) counted games with play-by-play and the preregistration (1,077) counted games loaded. Both were right.
- 214,128 possessions; 2,148 team-games. None of the 153 sample games is in the held-out set (checked).

## Summary

| # | test | 2025–26 | held-out 2024–25 | threshold | verdict |
|---|---|---|---|---|---|
| 1 | Crash the glass (net rating per 100, per extra body per miss) | +18.1 ± 2.4 | **+19.1 ± 2.9** | ≥ +9.0 | **Held strongly** |
| 2a | Push after a steal | +0.21 | **+0.23 ± 0.02** | ≥ +0.10 | **Held strongly** |
| 2b | Do not push after they score | −0.12 | **−0.15 ± 0.02** | ≤ −0.06 | **Held strongly** |
| 3 | No reset after your own rebound (kick-out three minus reset) | +0.19 | **+0.18 ± 0.03** | ≥ +0.10 | **Held strongly** |
| 4 | Two-for-one (rest-of-quarter net, quick minus held) | +0.25 ± 0.09 | **+0.40 ± 0.09** | ≥ +0.12 | **Held strongly** |
| 5 | Late free throws, last 30 s, within 3 (points) | −9.8 | **−9.2 ± 1.8** as coded; **−4.3 ± 1.5** corrected | ≤ −5.0 | **Held strongly as coded; Unclear corrected.** See below: the coded version is biased. |
| 6 | Houston's visitors at the line | −4.9 ± 1.5 | not run | — | 2026–27 only, as preregistered |
| 7a | Cold off the bench, free throws, first 2 min (points) | −2.2 ± 0.6 | **−1.2 ± 0.6** | ≤ −1.1 | **Held** (not strongly: the interval includes zero) |
| 7b | Cold off the bench, threes, first 45 s (points) | −2.6 ± 0.8 | **−3.3 ± 0.9** | ≤ −1.3 | **Held strongly** |
| 8 | Tougher defender on a star | see prereg | not run | — | **Could not run**: no matchup data was downloaded for 2024–25 |
| 9 | Foul trouble: his foul rate; opponent's points | −60%; −0.003 ± 0.011 | **−46%; +0.046 ± 0.013** | ≥ 30% down; inside ±0.025 | **Did not hold** (the foul rate part held; the defense part failed) |
| 10 | No hot hand (three after two makes, vs own rate, points) | −1.9 ± 0.5 | **−2.0 ± 0.6** | ≤ +0.5 | **Held** |

Ten primary tests (counting 2a/2b and 7a/7b as the preregistration does): **8 held** (7 strongly), **1 did not hold** (9), **1 could not run** (8), plus test 6 kept for 2026–27. Test 5 holds as coded but is unclear once its bias is fixed.

### Game-theory predictions (secondary)

| # | prediction | held-out 2024–25 | verdict |
|---|---|---|---|
| G1 | Crashing best whatever the defense does | crash better in both columns (+3.3, +3.4 per 100) | **Held** |
| G2 | Staying home best for the defense | leaking very slightly better in both rows (+0.1, +0.25 per 100) | **Did not hold** (by a hair; crashing still dominant) |
| G3 | The leak-out does not pay | +0.003 ± 0.005 | **Held** |
| G4 | A three always beats waiting, 6–21 s | +0.14, +0.19, +0.19, +0.25, +0.27 | **Held** |
| G5 | The long two is the marginal shot, 12–21 s | +0.02, +0.05, +0.07 | **Held** |
| G6 | Teams down 1–3 start fouling at 20–30 s | 26% at 20–30 s; 7% at 30–45 s | **Held** |
| G7 | Down three, the three rarely goes in | 20.0% (80) | **Held** |
| G8, G9 | Defender on role players; star on a lower-scorer defender | — | **Could not run** (no matchup data) |

### Predicted to stay empty

| prediction | held-out 2024–25 | verdict |
|---|---|---|
| Situation-specific defense does not carry over (< 0.35): after steals, transition, at the rim | −0.32, +0.18, −0.18 | **Stayed empty** |
| No strength-against-weakness interactions (inside 2 SE) | all six products inside 2 SE | **Stayed empty** |
| Plays after own timeout no better | 1.07 against 1.12 | **Stayed empty** |
| Arenas other than Houston: even-odd < 0.4 | 0.36 | **Stayed empty** (close to the line) |
| Icing inside ±3 | −0.2 ± 1.5 | **Stayed empty** |
| Attacking a defender in foul trouble inside ±0.025 | +0.046 ± 0.013 | **Did not stay empty** (same as test 9) |
| First possession of a quarter at least 0.03 below other dead-ball starts | 1.02 against 1.12 (−0.10) | **Held** |

## What changed from the preregistered procedure, and why

Rule 1 allows only the schema name and season string to change. All changes are listed here.

1. **Schema.** A new schema `h2425` holds read-only views over `s2425`, filtered to the held-out games, with the 2025–26 table names (`setup_views.sql`). Nothing in `games`, `league` or `s2425` was changed.
2. **Tables not downloaded for 2024–25.**
   - **Schedule:** rebuilt from play-by-play (home and away teams) and team box totals (scores). It matches the play-by-play final score in all 1,074 games.
   - **Four-factors, hustle and matchup boxes:** empty views, so `scoreboard.py`'s left joins leave those feature columns blank. No primary test uses them, except test 8 and G8–G9, which could not run.
3. **Code.** The 14 preregistered scripts were copied to `prereg_2425/code/`. Their sha256 hashes matched the preregistration before copying. The only edits are table and schema names, plus the season label (`"2025-26"` → `"2024-25 held-out"`) in `exploit1.py`, `exploit2.py` and `exploit3.py`. Results go to `prereg_2425/results/`, so the 2025–26 results are untouched.
4. **Run order and error handling.** `more2.py`, `more3.py`, `unset.py` and `gametheory.py` run their analyses in one loop with no error handling. On 2024–25 an earlier analysis in each stopped the loop:
   - `more2.rest` and `more3.letdown`: `s2425.game_log_team` is now empty (see below).
   - `more3.hustle`: no hustle boxes.
   - `gametheory.star_equilibrium`: no matchup data.

   `run_rest.py` and `run_gametheory.py` call the same functions in the same order, one at a time. The functions themselves are unchanged. `early_shots.py` failed only because its output folder is made by a script that runs later; it was rerun after `unset.py`.
5. **Test 5 implementation.** The preregistration names `more2.clutch_ft`. That function uses the last 120 seconds and a rate that includes the shot itself, so it cannot produce the preregistered numbers. `test5_late_ft.py` implements the written definition: last 30 s of the 4th or overtime, within 3, each attempt against the shooter's rate on his *other* free throws (20 or more).
   - On 2025–26 it reproduces the preregistered numbers when the margin is read from the play-by-play row: −10.1 on 423 attempts against the preregistered −10.2 on 421, and −8.8 on 258 against −9.1 on 258.
   - **That row's score already counts the free throw if it went in.** A made free throw by a team up 3 makes the lead 4 and drops out of "within 3"; a miss stays in. So the coded version keeps misses and drops makes, mostly for the leading team, which shoots most late free throws.
   - Measured before the shot, 2025–26 is **−5.3 ± 1.9** (507), not −10. Held-out is −9.2 as coded and **−4.3 ± 1.5** corrected.
   - Both are reported. The corrected number is the real finding: a drop of about 4–5 points, consistent with Cao, Price & Stone (2011). The "leading team drops most" result is likely the same artifact.

## Other things found while running

- **`s2425.game_log_team` is empty (0 rows).** Earlier 2024–25 results used it (rest, letdown and arena checks in `more2_2425.json`, `exploit1.py`). It was probably overwritten by a later load. Re-pull it if those checks are needed.
- **Team rebounds** carry the team's id as `person_id` and `team_id` 0. The `team_rebound` flag in `levers.after_oreb` (`pid == tid`) is never true. It is not used in that function's output, so no published number changes.
- **"Shots with 12 to 16 seconds used score 0.96"** in `FINDINGS.md` counts every trip whose first action came then, including turnovers and trips to the line. Counting only resets that end in a shot, it is 1.04.

## Notes for the paper (offensive rebounding)

- **Crash, test 1:** held strongly. The halves are +16.4 and +22.2.
- **The transition cost estimate moved.**
  - Defensive rating per extra body: **+3.5 ± 2.2** held-out, against −0.9 ± 1.8 in 2025–26.
  - Opponent fast-break points: −0.8 ± 1.2.
  - **Guard crashes:** defensive rating **+13.3 ± 3.9** per extra guard near the miss, against +3.0 ± 3.6 in 2025–26. Bigs −2.5 ± 3.1, forwards +2.4 ± 3.5.
  - The paper should say: crashing bigs and forwards shows no defensive cost; guard crashing may.
- **Missed free throws:** rebounded 13.2% (13.6% in 2025–26). A team trait: split-half 0.61; season to season r = 0.50 across the 30 teams.
- **After the rebound, test 3:** held. Kick-out three 1.36, reset 1.18, putback 1.49.

## Files

| file | what |
|---|---|
| `setup_views.sql` | the `h2425` schema |
| `code/` | copies of the preregistered scripts, schema names changed |
| `run_rest.py`, `run_gametheory.py` | drivers for the functions skipped by the stopped loops |
| `test5_late_ft.py` | test 5 as written, checked on 2025–26 first |
| `results/` | all outputs; `logs/` has every run |
