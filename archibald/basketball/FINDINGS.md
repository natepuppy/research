# What we found in the 2025–26 NBA data

Condensed 30 Nov 2026. The full-length wording is kept unchanged in `FINDINGS_full.md`. Every finding, dead end and number is still here; repeats were merged and sentences cut. A much shorter reading copy is `FINDINGS_short.md`.

> **Corrections, 14 Dec 2026** (from running the preregistered test; details in `prereg_2425/RESULTS.md`). The text below is not yet edited; read these first.
>
> - **Finding 6 is about half as large.** The late free-throw numbers read the score *after* each free throw, so a made shot by a team up 3 drops out of "within 3" and a miss stays in. Measured before the shot: **−5.3 ± 1.9** in the last 30 seconds (2025–26), −4.3 ± 1.5 held-out, not −10. "The leading team drops most" is probably the same artifact. Use the shooter's rate minus about 5, not 10, for whom to foul.
> - **Foul trouble (s2, s5, s6) did not hold.** In the held-out games, opponents scored +0.046 ± 0.013 more a trip with a defender in foul trouble on the floor. "Leave him in, the defense is the same" is not established.
> - **Guard crashes may cost on defense.** Held-out: +13.3 ± 3.9 defensive rating per extra guard near the miss (2025–26: +3.0 ± 3.6). Bigs and forwards still show none.
> - **"Shots with 12 to 16 seconds used score 0.96"** (finding 3) counts every trip whose first action came then, turnovers and trips to the line included. Resets that end in a shot: 1.04.
> - The held-out 2024–25 count: 1,077 loaded, 1,074 with play-by-play. Both numbers in these files are right.

## How to read this

- **This season:** play-by-play for 1,228 of 1,230 games (246,709 possessions). League tables are the full season. Hustle, defensive and matchup boxes exist for 766 team-games only (backfilled games are marked `partial`).
- **Last season:** a 153-game sample of 2024–25 plus the full-season team tables (schema `s2425`). Every 2024–25 number here is that sample.
- **Not yet looked at:** the other 1,074 games of 2024–25 finished downloading on 24 Nov. They are held for the test in `PREREGISTRATION_2026-27.md`. The 153 used game ids are in `results/exploit/s2425_sample_153_game_ids.txt`; the `results/exploit/*_s2425.pkl` caches are still the 153.
- **±** is one standard error. **Halves** are even-numbered and odd-numbered games, estimated separately.
- **Points** are points per possession unless it says a game or per 100. For shooting percentages, "points" are percentage points.
- **Push / quick** means the first action comes within 8 seconds.
- **Garbage time is dropped** unless noted: last 3 minutes of the 4th or later, or a lead over 20.
- Numbers are the full-season rerun unless marked "first 665 games" or "first 388 games".

| tag | script | covers |
|---|---|---|
| none | `scoreboard.py`, `unset.py`, `early_shots.py`, `act.py`, `levers.py`, `matchup_patterns.py`, `lineups.py` | the first pass (29 Oct), rerun on the full season 30 Oct |
| (s2) | `more.py` | set plays, discipline, foul trouble, bench windows, hot hand, icing, timeouts, clutch clock |
| (s3) | `more2.py` | who rebounds, blocks, missed free throws, rest, clutch free throws, home whistle, referees |
| (s4) | `more3.py` | hustle, missed-free-throw rebounds, momentum, letdown games, fouling up three |
| (s5) | `xbase.py`, `exploit1.py`, `exploit2.py`, `exploit3.py` (20 Nov) | next-possession values, turnover costs, arenas, who is on the floor, what is specific to an opponent |
| (s6) | `gametheory.py` (20 Nov) | what happens when the other side answers; decisions in wins. Corrected the hot hand and item 5. |

Everything is under `research/archibald/basketball/`. Code is in `code/`. Results are in `results/`: `levers/summary.json`, `more.json`, `more2.json`, `more3.json`, the `*_2425.json` checks, `exploit/` (`exploit1.json`, `exploit2.json`, `exploit3.json`, `team_weaknesses.csv`, `team_opportunities.csv`) and `gametheory/summary.json`. Rerun order: `scoreboard.py`, then `levers.py`, `more.py`, `more2.py`, `more3.py`. The memo draft is `MEMO_ARCHIBALD_draft.md`. `pull_2425_full.py` is the 2024–25 download.

---

## The short version

What each finding is worth. "Points a game" is how much a team's scoring margin changes. One point a game is about 2.2 wins over an 82-game season.

**Choices a team can change**

| what the team does differently | points a game | wins a season | note |
|---|---|---|---|
| Sends more players to the offensive glass on missed shots | about 2.4 | about 5 | Finding 1. For a normal game-to-game increase in crashing. |
| Rebounds its own missed free throws like the best team (26%) instead of the worst (8%) | 0.45 | about 1 | Part of finding 1. Same habit as the row above, so do not add the two. |
| Stops rushing a shot after the opponent scores | 0.4 | about 0.9 | Finding 2. |
| Shoots quickly after its own offensive rebound instead of resetting | 0.1 to 0.3 | 0.2 to 0.7 | Finding 3. |
| Takes the two-for-one every time instead of never | 0.25 | about 0.5 | Finding 4. |
| Gets the opponent into the penalty earlier | up to 0.5 | up to about 1 | The gap between the most and least extreme teams. |
| Has one fewer turnover stolen a game | 1.55 | about 3.4 | Known already, and not a simple switch. |

**Things that happen to a team**

| what happens | points a game | wins a season | note |
|---|---|---|---|
| Visitors miss free throws in Houston | about 1, in Houston's 41 home games | about 1, for Houston | Finding 7. Cause unknown. |
| The second night of a back-to-back | about 2 lost, in those games only | — | Known already. The schedule decides it. |
| Players just off the bench shoot worse | 0.3 | about 0.7 | Every team pays it. Useful for whom to foul. |
| The first possession of each quarter scores less | 0.3 | about 0.7 | Every team pays it. |
| The first two possessions after substituting on offense score less | 0.2 to 0.3 | 0.4 to 0.7 | Not established. |

**Real, but not a points-a-game number**

- Finding 5, a tougher defender on a star: it changes who shoots. The team's points barely move.
- Finding 6, late free throws: shooters make 10 percentage points fewer in the last 30 seconds of a close game. Fouling the right player is worth up to 3 points of win probability each time, in about a quarter of games.

Not priced, because no points-a-game figure was established: shooting before the final second at the end of a quarter (a lean, not confirmed last season), contesting more shots, challenges, unused timeouts, discipline points. The three free decisions together (two-for-one, steal push, no push after a make) are worth 0.07 to 0.43 points a game by team, 0.15 to 0.9 wins; see `team_opportunities.csv`. The wins conversion is from the 30 teams this season (correlation 0.97).

---

## Promising

Ranked by how much they move the score and how well they held up.

### 1. Crash the offensive glass

More bodies within 3.5 feet of a miss buy rebounds and points, and do not come back as fast-break points.

Within a team, one extra body per miss (2,444 team-games):

| | this season | last season |
|---|---|---|
| Offensive rebound rate | +0.24 | |
| Offensive rating per 100 | +17.3 | |
| Defensive rating | −0.9 ± 1.8 (a wash) | |
| Opponent fast-break points per 100 | +0.4 ± 1.0 (a wash) | −1.5 ± 3.5 |
| Net rating | +18.1 ± 2.4 (halves +15.6, +20.7) | +22 ± 8 |

- A one-standard-deviation swing inside a team is 0.13 bodies per miss, about 2 points a game.
- Across all 30 teams, both seasons, offensive-rebound chances track second-chance points at about 0.9.
- "Crashing teams also defend better" showed in this season's team table and not last season's. Treat the defense as a wash.
- Whether the defense can answer by leaking out: it cannot. See Game theory.

Who should go:

- The closest body is a big 60% of the time, a forward 27%, a guard 12%. All three convert chances into rebounds; bigs best.
- On rim misses the offensive rebound goes to a big 44% of the time. On missed threes: guards 34%, bigs 32%, forwards 32%.
- A guard as the second body did not hurt the defense (−0.05 ± 0.89) and added a little to the rebound rate.
- More guard crashes show no defensive cost (+3.0 ± 3.6; halves +8.6 and −1.9). Earlier cuts pointed the wrong way (+7.4 ± 5.7 on the first 388 games, +14.6 ± 11.9 last season); none clear the noise.
- Furthest below the top quarter of big-and-forward crashing (first 388 games): Oklahoma City, Sacramento, Indiana, Boston, Washington, Milwaukee. Already there: Houston, Portland, Charlotte, Utah.

**The missed free throw is the cheapest crash. (s4)**

- 4.5 last-of-trip free throws a game are missed (deliberate end-game misses dropped). The shooting team rebounds 13.6% (halves 14.3%, 12.9%).
- A stable team trait (split-half 0.69): Charlotte 27%, Portland 26%, Houston 21%, Minnesota 20%, Phoenix 19%; New Orleans 7%, Cleveland 8%, Denver, Atlanta, Oklahoma City 9%.
- Going from 8% to 26% on your own 2.25 misses a game is about 0.45 points a game.
- No transition cost: pushing after a missed-free-throw rebound scores −0.05 ± 0.05.
- First 665 games only, not rerun: 1.15 points after the rebound; the defensive ranking (Minnesota and Houston 8%, Clippers 20%); correlation 0.65 with team offensive-rebound rate (same trait as the general crash).

### 2. Push after a steal. Do not push after they score.

| how the possession starts | this season | last season |
|---|---|---|
| Steal | +0.21 (1.39 vs 1.18). Halves +0.19, +0.24. | +0.33 (1.42 vs 1.10) |
| Opponent scores | −0.12 (1.01 vs 1.13). Halves −0.15, −0.10. | −0.17 (0.95 vs 1.11) |
| Rebound of a miss from far out | +0.03. Both halves small and positive. | +0.01 |
| Rebound of a miss inside 10 feet | +0.10. Halves +0.12, +0.07. | +0.02. A tie. Not a rule. |

- The early layup is what pays: 1.73 after a steal (same last season), 1.59 after a short miss. A three after a steal is 1.36.
- A floater or pull-up two after a steal: 1.28 against 1.18 for walking it up. Both halves agree; it does not clear the noise. Not a rule, and not worse.
- Some of the value is a foul: possessions that reach the line within 8 seconds score 1.62.
- Teams push after 73% of steals and 7% of makes (about 3 a game). Stopping the bad push is about 0.4 points a game.
- 4th quarter: the steal push stays large (+0.19, push rate 70%; +0.39 last season). After a defensive rebound it is +0.09, and slightly negative last season. No claim.
- The push gain is about the same at every opponent crash rate.

### 3. After your own miss, do not reset the offense

The shot clock only goes back to 14, so "run a play" means shooting late. Rest-of-possession points:

| what they do next | 2025–26 | 2024–25 | share this season |
|---|---|---|---|
| Put it back within 3 seconds | 1.52 | 1.45 | 26% |
| Another rim shot within 8 seconds | 1.50 | 1.52 | 4% |
| Kick-out three within 8 seconds | 1.36 | 1.33 | 19% |
| Quick floater or mid-range two | 1.17 | 1.12 | 9% |
| Reset, more than 8 seconds | 1.17 | 1.12 | 10% |

- The late part is the bad part: shots with 12 to 16 seconds used score 0.96 this season, 0.86 last season.
- A kick-out three at a normal 37% beats resetting by about 0.2. The full season did not move these.
- Reset most: Charlotte 15%, Golden State 13%, Boston 13%, Houston 12%, Clippers 12%. Least: Washington 5%, Utah 8%, New Orleans 8%.
- Worth roughly 0.1 to 0.3 points a game.

### 4. Take the two-for-one

Possessions starting with 28 to 36 seconds left in quarters 1–3. Teams go quick only 27% of the time. Own points minus the opponent's for the rest of the quarter:

| | quick | held | gap |
|---|---|---|---|
| This season (2,267 chances) | +0.68 | +0.43 | +0.25 ± 0.09 (halves +0.23, +0.28) |
| Last season (279 chances) | +0.65 | +0.26 | +0.39 |

- The held possession is itself a bad shot: 1.11 against 1.34 for the quick one (last season 0.94 against 1.04).
- The weak half from the first 665 games filled in on the full season.
- About one chance per team per game, so about 0.25 points a game for a team that never takes it.
- Oklahoma City takes it 50% of the time. Charlotte 12%, Milwaukee 14%, Indiana 16%, Lakers 19%.

### 5. A tougher defender takes a star's shots, not the team's points

5,624 matchup pairs with at least 30 possessions. Tracked matchup time covers about 37% of minutes; "minutes guarded" and "possessions attacked" are the same split.

First measure (a defender who usually gives up less):

- A star shoots less and his line drops: about 3 points over a game for a normal gap between defenders, about 9 for a very large one.
- His shooting percentage stays put. The team's points on those trips do not follow him down; someone else takes the shot.
- Medium scorers move less. Role players barely move.
- The defender explains about 10% of the variance in a star's points and 18% in his attempt rate, after his own season rate.

**Rechecked with a fairer measure. (s6)** "Usually gives up less" mixes a defender who holds scorers below their own rate with one who is mostly put on non-scorers. Separated, defender's club held fixed, per standard deviation (defenders with 150 or more other tracked possessions; 1,389 star pairs):

| star against a defender who… | star's attempts | star's points | his points per shot | teammates' points | team's points |
|---|---|---|---|---|---|
| holds scorers below their rate | −0.021 ± 0.002 (of 0.200) | −0.029 ± 0.004 (of 0.265) | +0.005 ± 0.020 | +0.023 ± 0.006 | −0.006 ± 0.007 (halves of defenders −0.006, −0.002) |
| is usually put on lower scorers | +0.010 ± 0.003 | +0.013 ± 0.005 | | +0.024 ± 0.007 | +0.037 ± 0.008 |

- The heading stands: teammates make up about four fifths of what the star loses; the rest is inside the noise.
- Without holding the club fixed the team is at −0.014 ± 0.007. That is tough defenders playing on good defenses.
- The second row is the larger number and is a candidate, not a finding. It is most likely a switch or cross-match, so it may measure trips the offense had already won. Medium scorers +0.010 ± 0.005; role players +0.005 ± 0.008.
- A good individual defender on a role player is a gift: the team scores +0.023 ± 0.009 more (halves +0.027, +0.037). On a medium scorer, +0.009 ± 0.005.

### 6. Free throws in the last 30 seconds of a close game go in 10 points less often (s3)

4th quarter or overtime, score within 3. Each free throw against the same shooter's rate on his other free throws (20 or more).

| time left | drop |
|---|---|
| Under 10 seconds | −10.2 ± 2.2 (421) |
| 10 to 30 seconds | −9.1 ± 2.7 (258) |
| 30 to 60 seconds | −0.9 ± 2.9 |
| 60 to 120 seconds | +0.4 ± 2.1 |
| Whole last two minutes | −5.6 ± 1.2 (1,212; halves −5.4, −5.7) |

- On the first 665 games this looked like a 7-point drop over the whole two minutes. It is the last 30 seconds.
- Last season: −3.6 ± 4.9 (84 attempts). Same direction, too few.
- Not deliberate missing: the leading team drops most, −7.4 ± 1.7 (673). The trailing team is −5.0 ± 2.0.
- Every tier of shooter drops: under 70% −6, 70–80% −5, 80–90% −5, over 90% −11.
- Placebos: same players in quarters 1–3, +0.1 ± 0.2. Last two minutes of a blowout, −0.1 ± 1.4 (839). Three to five minutes left, within 5, 0.0 ± 1.1 (1,272).
- About 4 of these free throws in each of the 24% of games that get there; a bit over half are in the last 30 seconds.
- If you are fouling while trailing inside 30 seconds, take 10 points off the shooter's rate.
- The player list from the first 665 games (Harden, Gilgeous-Alexander down; George, White steady) was 12 to 22 attempts each and was not rerun.

### 7. Visiting teams miss free throws in Houston (s5)

Every visiting free throw against the same shooter's rate in all other buildings (30 or more elsewhere, both seasons pooled).

- This season: −4.9 ± 1.5 (850 attempts), the lowest of 30 arenas.
- Last season's sample: −7.0 ± 3.6 (152). Last season's full team logs, not adjusted for who shot: −3.6 on 743 attempts, second-lowest of 30 (the Clippers' building was lowest at −3.0 and is +2.5 this season). This season's unadjusted number is −4.8 on 872.
- Not a late-game crowd effect: quarters 1–3 −5.2 ± 1.6, 4th −5.4 ± 2.5.
- Not the rims: Houston's own shooters are +0.1 ± 1.3 at home, and its home-minus-road free-throw percentage is −0.6 and +0.4 in the two seasons.
- Visitors take about 21 free throws there, so about one point a game in every Houston home game. Cause unknown.
- Caveat: the worst of 30 arenas is expected to be about −3 by luck. What makes it a candidate is the same building being 3.6 low the season before.
- The two seasons were looked at together when Houston was picked out (lowest on the two combined, −4.2). Last season is a second sample, not an out-of-sample test. A third season would be one.
- Arenas in general are not a thing: spread across buildings 1.9 points against 1.4 from noise, even-odd 0.24, season-to-season 0.19. Oklahoma City (−3.6 ± 1.4) and New York (−3.1 ± 1.5) were low this season and not last.

---

## Smaller, real, not a priority

**The bonus.**

- Being in the penalty is worth +0.028 points per possession (halves +0.038, +0.018). It was +0.05 on the first 665 games and last season.
- Free-throw trips go from 11.5% of possessions to 18.0%.
- Teams spend about 6 minutes a game with the opponent in the penalty (New York 4.6 on offense, Dallas 7.5). On defense Washington is in it most (8.0 minutes), Dallas least (4.2).
- Within a team each extra minute is +0.16 ± 0.07 net rating. Getting there early is maybe half a point a game at the extremes. Real and small, not a hidden point a game.

**Challenges exist and win.** 1,739 in 1,228 games, 0.71 per team-game, won 65% (60% in the 4th). The play-by-play does not say which team challenged (`team_id` is 0 on replay rows), so per-team use cannot be measured.

**Foul trouble: leaving him in costs nothing at either end. (s2, s5, s6)** "In trouble" is one more foul than the quarter number at the start of the possession (2 in the 1st, 3 in the 2nd, 4 in the 3rd, 5 in the 4th). 5.8% of possessions have such a defender on the floor.

- *Sitting a starter with two first-quarter fouls buys nothing (s2).* 1,021 cases, 0.83 a game; coaches pull him within 90 seconds 68% of the time.

  | | fouled out | reached five | minutes |
  |---|---|---|---|
  | Sat | 4.5% | 19.7% | 27.2 |
  | Stayed | 3.6% | 17.9% | 29.1 |

  Foul-out gap 0.8 ± 1.3 points, minutes gap 2.0 ± 0.5. Last season (95 cases): sat 1.7% fouled out, stayed 0%; 27.9 against 31.1 minutes. Sitting costs about 2 starter minutes and prevents no measurable foul-outs. Coaches sit the players they worry about most, which should make sitting look better, not worse.
- *On defense (s5),* against the same player in the same quarter of other games: his fouls drop from 1.75% of defensive possessions to 0.69% (60% less; about the same for bigs, forwards and guards). Opponent's points −0.003 ± 0.011 (halves +0.001, −0.007).
- *Attacking him gains nothing (s5).* Opponents go to the rim more (+2.2 ± 0.6 points of first shots, both halves) but make 1.6 ± 0.9 points fewer; free-throw trips +0.4 ± 0.4.
- Last season's sample: points −0.010 ± 0.040, fouls 2.2% to 1.0%, rim share +2.0 ± 1.8.
- *On offense (s6),* his team scores +0.027 ± 0.011 more with him on the floor, but those possessions are in the bonus 19% of the time against 9% (a tight whistle). With the bonus and part of the quarter held fixed: +0.020 ± 0.011 (halves +0.032, +0.013), free-throw trips +0.7 ± 0.3 points. He takes the first shot as often as usual (+0.6 ± 0.4 points); turnovers −0.3 ± 0.3.
- Caveat: coaches choose who stays in, so this describes the players they trusted.
- Two wrong first cuts, recorded so they are not repeated. Counting fouls at the first action showed +0.045 points and double the free-throw trips: the foul on that possession was being counted as "already in trouble". Comparing inside the same game showed the defense improving (−0.030): regression to the mean, because the stretch before trouble is by definition one where fouls were being called.

**The first possession of a quarter is a bad one. (s2)**

- Q1 1.02, Q2 1.07, Q3 1.06, Q4 1.09, against 1.13 for other dead-ball starts. Last season: 0.99, 0.98, 1.14, 1.04.
- More turnovers: 17.1% against 14.8%.
- Four a game per team, so about 0.3 points a game left on the table, by both teams. Team samples are too small to rank anyone.

**Plays drawn up after a timeout do not beat flow offense. (s2)** After the team's own timeout: 1.08 against 1.13 for other dead-ball starts (6,786; halves 1.10, 1.07). Last season 1.07. Team numbers from the first 665 games sat on about 130 possessions each and were not rankable.

**Discipline points are real but did not track winning. (s2)**

- Teams give away about 2.0 points a team-game: shot-clock violations 0.67, technical free throws 0.44 (82% made), fouls on three-point shooters 0.38, backcourt/8-second/5-second 0.17, defensive three seconds 0.13, flagrants 0.10.
- Within a team, games with more points given away had a better net rating (+0.46 ± 0.21 per point). Something about leading causes these, so the count is not a lever as measured.
- The Detroit 2.8 / Miami 1.2 ranking was the first 665 games and was not rerun.

**Unused timeouts. (s2)** In close games (final margin 5 or less) teams finish with 0.82 unused; 24% of close team-games and 13% of close losses end with two or more. Houston 1.6 a game, Utah 1.4, Portland 1.2; Denver, Sacramento, Oklahoma City 0.3. An observation; no measured cost.

**Cold off the bench. (s5)** Each attempt against the shooter's own rate, taking out the kind of attempt (first or second free throw; pull-up, step-back, catch-and-shoot), garbage time, the last two minutes of the 4th for free throws and the last 30 seconds of each quarter for shots.

- Free throws, first two minutes after checking in: −2.2 ± 0.6 (6,921; halves −2.3, −2.3). Gone after two minutes (−0.1, −0.4). Players who started the quarter: +0.6.
- Threes, first 45 seconds: −2.6 ± 0.8 (4,272; halves −1.9, −2.7). First two minutes: −1.8 ± 0.5.
- Long twos, first 45 seconds: −2.1 ± 1.3.
- Last season points the same way and is far too small (free throws −1.7 ± 3.1, threes −0.7 ± 2.1).
- No fatigue the other way: out seven minutes or more, −0.3 ± 0.7 on free throws and −0.3 ± 0.7 on threes.
- About five threes and three free throws per team-game fall in those two minutes, so roughly 0.3 points a game. For the defense it is a tiebreaker on whom to foul and whom to leave, not a scheme.

**The first two trips after an offense changes players score less. (s5)** Same ten players on the floor, first trips of the stretch against later ones, after taking out how the possession started, timeouts, dead-ball fouls and the time of the quarter.

| who substituted | first trip | first two trips | last season |
|---|---|---|---|
| Only the offense | −0.033 ± 0.016 | −0.049 ± 0.014 (halves −0.045, −0.053) | −0.113 ± 0.045, −0.069 ± 0.042 |
| Only the defense | −0.002 ± 0.017 | −0.020 ± 0.014 | −0.016, +0.002 |

- New defenders are ready and new scorers are not, but the clean contrast is only −0.03 ± 0.02 this season.
- About six such trips per team-game, so 0.2 to 0.3 points a game.
- It does not matter whether the new group gets the ball first or defends first (−0.031, −0.038).
- Not established. Listed because both seasons and both halves agree in sign and it matches the cold-shooter result.

**Holding for the last shot of a quarter and shooting in the final second. (s5)** Possessions starting 13 to 24 seconds left in quarters 1–3 (1,613; 0.66 per team-game). Own points minus what the opponent scores in the rest of the quarter, by when the shot went up:

| shot went up with | net points |
|---|---|
| Final second (24% of them) | 0.79 ± 0.06 |
| 1 to 2.5 seconds | 0.92 |
| 2.5 to 4 seconds | 0.89 |
| 4 to 6 seconds (9%) | 1.23 ± 0.11 (halves 1.10, 1.34) |
| 6 or more | 0.82 (the opponent gets 0.89 back) |
| Fouled | 1.26 |
| Turned over | −0.48 |

- The 4-to-6 window scores 1.39 on 49% shooting and gives up 0.20.
- Last season's 192 possessions do not line up (final second 1.07, 4 to 6 seconds 1.06).
- The good shots may just be the ones that came open earlier. A lean, not a rule: do not treat the buzzer as the target.
- Only weakly a team trait (even-odd 0.24). Final-second share: Charlotte 37%, Minnesota, Phoenix, Portland 31%; Dallas 7%, Houston 12%, Oklahoma City 14%.

---

## Known already, confirmed here, should be in the model

**Rest. (s3)** Full-season game logs, within team, controlling for home court.

| | this season | last season |
|---|---|---|
| Own back-to-back | −1.7 ± 0.8 | −3.1 ± 0.9 |
| Opponent on a back-to-back | +2.0 ± 0.8 | +2.7 ± 0.9 |
| Each day of rest edge (capped at 3) | +0.8 ± 0.4 | +1.3 ± 0.3 |
| Home court | 1.7 | 1.9 |

- Raw margins by days of rest this season: one day −1.2, two +0.2, three +0.9.
- The fatigue is offense (offensive rating −1.5 ± 0.8 on a back-to-back), not pace (−0.2 ± 0.3), distance run, deflections, contested shots or rebounding, all flat.
- By shot type (s5): two-point percentage −0.5 in both seasons, threes +0.1 and −0.8, points −1.0 and −1.9. Not one shot type.
- Halves disagree on size this season (+0.3, −3.7). Lean on both seasons: about 2 points for a back-to-back.

**Hustle stats, sorted into real and mechanical. (s4)** 766 team-games, within team, effect of one standard deviation on net rating per 100:

| stat | effect | what it is |
|---|---|---|
| Contested shots | +1.7 ± 0.5 (halves +2.6, +1.0) | Real defense. Contesting 7 more points of the opponent's shots (league average 45% contested) lowers their effective field-goal percentage 1.7 points and defensive rating 2.4 ± 0.4. The clearest effort lever in the tracking data. |
| Deflections | +2.1 ± 0.5 (halves +1.9, +2.3) | All turnovers. One standard deviation (5 deflections) is 1.3 points of opponent turnover rate; after controlling for turnovers, +0.1 ± 0.2. A turnover counted twice. |
| Defensive box-outs | +1.2 ± 0.5 raw | Mechanical. 0.1 ± 0.2 after controlling for the opponent's shooting; no effect on their offensive-rebound rate (0.000 ± 0.001). More misses means more box-outs. |
| Charges drawn | +0.9 ± 0.5 per 0.6 charges | A charge is a turnover. Mechanical. |
| Screen assists | offense +1.1 ± 0.4, defense +1.0 ± 0.4 worse | Net zero. |
| Loose balls, passes, touches, offensive box-outs | within ±0.7, halves disagree | Nothing. |

**What a turnover costs, by kind. (s5)** Cost is the 1.36 points a possession is worth when it is not turned over, plus what the opponent's next possession scores above the 1.15 it scores after a normal ending.

| kind | cost, 2025–26 | cost, 2024–25 | per team-game |
|---|---|---|---|
| Lost ball, stolen | 1.55 | 1.55 | 2.6 |
| Bad pass, stolen | 1.54 | 1.54 | 4.2 |
| Lost ball out of bounds | 1.39 | | |
| Offensive foul | 1.38 | 1.32 | |
| Bad pass out of bounds | 1.33 | 1.39 | |
| Travel | 1.31 | | |
| Shot-clock violation | 1.30 | 1.13 | |

- A stolen ball costs about 0.2 more than a dead one, the same at 3 or 20 seconds into the possession.
- Turnovers stolen a game: Boston 4.9, Philadelphia 5.9, Oklahoma City 6.0; Portland 9.1, Chicago, Washington, Golden State 7.8.
- Being stolen from is a stable trait (even-odd 0.72) and so is stealing (0.71). They add: a careless offense against a stealing defense loses exactly the sum (product 0.0000 ± 0.0006 per possession).

**What the next possession is worth, by how this one ended. (s5)** Opponent's points on its next possession:

| after | this season | last season |
|---|---|---|
| A steal | 1.34 | 1.34 |
| A defensive rebound | 1.19 | 1.15 |
| A rebounded missed free throw | 1.15 | 1.11 |
| A dead-ball turnover | 1.14 | 1.13 |
| A made basket | 1.13 | 1.11 |
| Made free throws | 1.11 | 1.12 |

- A missed shot costs 0.06 on the next trip compared with a make.
- A miss at the rim costs slightly more than a missed three this season (1.23 against 1.18) and no more last season.
- A miss that followed an offensive rebound costs no more than any other miss (1.175 against 1.19; last season 1.13 against 1.15). The third separate check that crashing has no transition price.

---

## Dead ends

Checked, and they do not move the score, or the data cannot answer them.

### Pushing and pace

- **Pushing after a short miss as a standing rule.** +0.12 this season, +0.02 last. The layup is good both years; the rest of the push was not, last year.
- **Early offense after a long rebound, and early floaters.** Ties. See item 2.
- **Who grabs the defensive rebound. (s3)** Guards 36%, forwards 29%, bigs 27%. Push after a guard's rebound: +0.08 ± 0.02 (halves +0.10, +0.06); last season −0.02 ± 0.04. Not a rule until a second season shows it.
- **Pushing after a block. (s3)** 8% of defensive-rebound starts. +0.03 ± 0.02 against other such starts (halves +0.08, −0.01); last season 0.00 ± 0.05. Not separate from the short-miss push, which did not hold last season.
- **Pushing after a missed free throw. (s3)** Teams push 17% of these. −0.09 ± 0.06; last season −0.04 ± 0.14. The defense is set. Lean against it; too noisy to call.
- **Answering a three with a three. (s5)** The possession after the opponent's made three scores −0.002 ± 0.009 against the one after a made two; teams take fewer quick threes after a three, not more. Last season −0.033 ± 0.025.
- **"One guard always stays back."** See item 1. A guard as second body had no measurable cost.
- **Tired fives. (s5)** Average time the five have been on the floor this quarter. A defense out seven minutes or more allows 0.053 ± 0.022 fewer points, because the fives that stay out are the starters; offense rises 0.017 a minute for the same reason. Pushing against a long-serving defense gains +0.10 ± 0.08 against +0.08 ± 0.01 otherwise, and offenses push 3.1 ± 0.8 points less often against one. Without a rating for every player this cannot separate tired from good.

### Late game and the clock

- **Slowing down with a 4th-quarter lead.** A first cut said slow leaders bleed 2.3 points more. That was the opponent scoring: a made basket forces a slow inbound. On the leader's own defensive-rebound starts, pace changes the rest of the lead by 0.01 ± 0.12 points per second; the win rate is 91% either way.
- **Milking the clock with a late lead. (s2)** Last three minutes, up 1 to 5. Possessions taking 18 or more seconds to the first shot score 1.02 against 1.22, and win 80.5% against 80.0%. Per second slower: +0.002 ± 0.001 win probability, halves on opposite sides of zero. Points lost and clock gained cancel. For the trailing team speed does not matter either (0.000 ± 0.001).
- **Clutch offense in general. (s2)** Last three minutes within 5: 1.15 against 1.16 normally (4,121 possessions). Trailing teams shoot sooner (median 12 s against 18 s) and score more (1.18 against 1.11), which is the leader's clock-milking, not a lesson.
- **Timeouts to stop a run.** After the opponent outscored them by 8 or more over 6 possessions, a timeout did nothing to the next 6: −0.26 vs +0.13 this season, +0.44 vs −0.08 last. Inside the noise. 503 runs this season, 112 last.
- **Take fouls.** 910 in 1,228 games, 0.74 a game. Of the 198 that line up with a possession, 58% are followed by free throws and the possession is worth 1.18, about what the break was worth. Not enough to say.
- **The foul to give. (s5)** The defense has one on 24% of end-of-quarter possessions and uses it 27% of the time. Used: 0.88 allowed. Kept: 0.96 (−0.07 ± 0.09; 211 against 570). None to give: 0.89. Last season +0.02 ± 0.31. Too few.
- **Heaves.** The 2025–26 rule change fixed the old habit. 89% of possessions starting 1.5 to 5 seconds left get a shot. Shots from 40 feet and out go in 2.2% (25 of 1,148). The teams that pass one up most still take about 82%.
- **Icing the free-throw shooter. (s2)** First free throws after a timeout: −1.6 ± 1.4 (992); last season +2.1 ± 3.3. Nothing.
- **Fouling when up three. (s4)** Too few cases to settle from counts. See Game theory.
- **The bonus as a big edge.** Real and small. See above.

### Matchups, lineups, size

- **Who guards whom, beyond shot volume.** See item 5. It changes the star's attempts, not the trip.
- **Defender stint length.** Longer stints looked like worse defense. It was transition possessions mixed in. How stable a team's assignments are has about no relationship with defensive rating.
- **Lineups built around the opponent's stopper.** Floor rebuilt from starters and substitutions (names needed accents stripped; team rebounds were being counted as players). A star is worth the same with the opponent's best defender on or off: +0.068 vs +0.087 on offense, inside the noise. Star-plus-defenders against star-plus-scorers was too noisy to call.
- **Attacking a defender in foul trouble. (s5)** More rim attempts, same points. See Foul trouble above.
- **Size against size. (s5)** Bigs on the floor, inside each offense and defense. Two bigs against one: +0.011 ± 0.013 (last season +0.10 ± 0.04 on 2,500 possessions). A defense with two bigs against an offense with one: −0.027 ± 0.012 (halves −0.006, −0.035); last season 0.00 ± 0.04. A defense with no big: +0.005 ± 0.010. Size moves where shots come from (two bigs on defense: 2 points fewer at the rim, 2 more threes; no big, the reverse; both halves) and offensive rebounds by under a point. It does not move the score in a way that repeats. Who the bigs are matters more than how many.
- **"They are bad at X" on defense. (s5)** Points allowed in one situation, beyond overall defense, do not repeat. See the next section.
- **Strength against the matching weakness. (s5)** Everything adds; nothing multiplies. See the next section.
- **Third-quarter teams and bench minutes. (s5)** Team net points per trip by part of the game, minus the team's overall number, even games against odd: 1st −0.18, 2nd −0.14, 3rd +0.18, 4th −0.06; first three minutes of the 2nd and 4th (benches) −0.11; of the 1st and 3rd (starters) +0.04; last three minutes of quarters −0.09. No part of the game a team is reliably better or worse in.
- **Bench windows. (s2)** First three minutes of the 2nd and 4th. League offense drops to 1.10 and 1.14 from 1.16. The spread of team net scores (0.7 to 0.85 points a game) was the size of sampling noise at 44 games. The entry above is the full-season answer.

### Streaks, momentum, schedule

- **The hot hand. (s2, corrected s6)**
  - A three after two straight makes: −1.9 ± 0.5 against the shooter's rate on his other threes (7,562). After two misses: +0.2 ± 0.4. Last season: +0.5 ± 1.7 and +0.9 ± 1.0.
  - The numbers first written (−2.3 and +0.7 this season; −2.5 ± 1.5 and +3.2 ± 0.9 last) used a season rate that already contained the streak's makes or misses. That pushes toward "hot shooters miss, cold shooters make", and it produced all of last season's effect.
  - Shot selection after two makes: 0.82 ± 0.10 feet farther out and off the dribble 3.3 ± 0.5 points more often (last season 0.87 feet, 3.2 points). Inside a minute: 1.04 feet, 5.8 points. After two misses: 0.29 feet closer, 2.1 points less often off the dribble.
  - With distance and shot type held fixed the drop is −1.8 ± 0.6, so the harder shot explains about a tenth of it. The rest may be tighter coverage, which is not in the play-by-play.
  - No hot hand and no cold hand. Do not feed the hot shooter. Do not pull the cold one.
- **Momentum. (s4)** After a team outscores the other by 8 or more over 6 possessions (not late in the 4th, lead 15 or less), its next 6 net +0.07 ± 0.08 (1,570 runs); last season +0.14 ± 0.20. Controlling for the margin, +0.07 ± 0.08. Runs do not continue.
- **Letdown and bounce-back games. (s4)** Within team, controlling for home court and back-to-backs. After a win by 20 or more: +2.7 ± 1.0, last season −0.1 ± 1.1. After a loss by 20 or more: +1.4 ± 1.0 and −1.8 ± 1.1. Per point of the previous margin: 0.005 ± 0.02 and 0.027 ± 0.02. After three straight losses: +0.3 ± 0.9 and −0.7 ± 0.9. The last game tells you nothing once you know the team.

### Officials and buildings

- **The home whistle. (s3)** Fouls on the home team 16.7 a game, visitors 17.0. Shooting fouls 10.3 against 10.5. Last five minutes of close games 2.13 against 2.19. No whistle. The home edge is 1.7 ± 0.5 points a game (1.9 last season). A late-close home scoring edge of +0.09 ± 0.03 a possession on the first 665 games was −0.08 ± 0.08 last season; no claim.
- **Referees. (s3)** 80 referees, 73 with 10 or more games. Individual call rates run 8.8 to 15.4 personal fouls a game and are stable (r = 0.61), but that is mostly the share of the crew's calls, not the crew's total. The three officials' leave-one-out averages predict +0.24 ± 0.13 actual fouls per expected foul (crews differ by only 1.4 expected fouls), +0.40 ± 0.24 free throws, +0.09 ± 0.42 points. No official is reliably home-friendly (split-half 0.02). Referee assignment does not move the score.
- **Arenas, apart from Houston's free throws. (s5)** Visitors' three-point percentage by arena: spread 1.5 points against 1.2 from noise; last season predicts this season at 0.20. Lakers (−2.7, −2.0), Clippers (−1.6, −2.9) and Sacramento (+2.5, +2.3) repeat in sign, about what chance gives with 30 buildings. League-wide, home teams shoot free throws +0.9 and 0.0 better than road teams in the two seasons, threes +0.7 and +1.0.

### Came back empty

- **Switching, help defense, playoff matchups.** `switches_on` is all zeros. No playoff matchup table. Synergy defense for cuts, putbacks, transition and misc is empty. The win-probability endpoint returns an empty body.

---

## Opponent-specific and on-floor edges (s5)

The question was what one team can exploit in a particular opponent. `team_weaknesses.csv` has every team, offense and defense, in 22 situations.

### What repeats about a defense is what it allows, not how well it defends it

"Carry-over" is how much of a team's gap from the league shows up in a left-out game (1.0 means all of it).

| what the defense gives up | spread across teams | even-odd | carry-over |
|---|---|---|---|
| Points per possession, all trips | 0.039 | 0.74 | 0.87 |
| Share of first shots at the rim | 2.7 points | 0.79 | 0.91 |
| Share of first shots that are threes | 2.4 | 0.74 | 0.90 |
| Share that are corner threes | 1.3 | 0.71 | 0.88 |
| Turnovers forced | 1.4 | 0.81 | 0.91 |
| Steals | 0.9 | 0.71 | 0.85 |
| Free-throw trips | 0.9 | 0.58 | 0.83 |
| Early offense allowed after its own miss | 2.2 | 0.62 | 0.72 |
| Offensive rebound allowed after a miss | 1.7 | 0.45 | 0.70 |

| points allowed in one situation, beyond overall defense | even-odd | carry-over |
|---|---|---|
| After a steal | 0.06 | 0.06 ± 0.18 |
| After a defensive rebound | 0.09 | 0.04 ± 0.22 |
| Half court | 0.07 | 0.15 ± 0.22 |
| Late in the clock | 0.03 | 0.18 ± 0.19 |
| First shot at the rim | 0.01 | 0.13 ± 0.19 |
| First shot a three | 0.19 | 0.15 ± 0.19 |
| First shot a two outside 4 feet | 0.32 | 0.25 ± 0.17 |
| After the offense's timeout | 0.33 | 0.12 ± 0.18 |
| Early offense, live ball | 0.17 | 0.40 ± 0.16 (last season 0.10 ± 0.17) |

So "they are bad in transition" or "they cannot guard the rim", read off points allowed, is the team's overall defense plus noise. Scout the first table. This season's ends of each (fewest first, then most):

| what the defense allows | least | most |
|---|---|---|
| Rim attempts | Boston 27%, Sacramento 31%, Houston 32% | Brooklyn, Chicago 39%; New Orleans, Washington 38% |
| Threes | Minnesota 37.5%, Indiana 38%, Orlando 39% | Utah, Boston, New Orleans, New York 46% |
| Corner threes | Minnesota 8.7%, Houston 9.1% | Oklahoma City 14.1%, New York 13.4%, Utah 13.1%, Denver 12.8% |
| Turnovers forced | Denver 11.7%, Chicago 12.4%, Indiana 12.8% | Oklahoma City 17.0%, Detroit 16.9%, Phoenix 16.6% |
| Free-throw trips | San Antonio 10.6%, Charlotte 10.9% | Washington 14.1%, Utah 13.6%, Detroit, Indiana 13.4% |
| Offensive rebounds after a miss | Denver 26%; San Antonio, Charlotte, Boston 27% | Washington, Memphis, Philadelphia 32%; New Orleans 31% |
| Running after its miss | Toronto 47%, San Antonio 48%, Boston, Oklahoma City 49% | Utah 56%, New Orleans 56%, Philadelphia 55% |

Teams that let you run more also give up more on those trips (0.44 across teams).

Offense is different:

- How a team scores on a kind of shot is its own trait beyond its overall offense: threes even-odd 0.54, carry-over 0.43 ± 0.17; twos outside 4 feet 0.51 and 0.45 ± 0.15; rim 0.40 and 0.65 ± 0.12; late clock 0.31 and 0.43 ± 0.16.
- The first trip of a quarter is weakly a trait too (even-odd 0.35 beyond overall, carry-over 0.15 ± 0.17), on 2.2 trips a game.
- What an offense chooses is the most stable thing in the table: three-point share 0.94, rim share 0.89, running after a rebound 0.89, offensive rebounding 0.86.
- Ignore the "beyond overall" carry-over for offense after a made basket and in the half court (−0.8 ± 0.3, −0.7 ± 0.3). Those are half of all trips, so subtracting the overall number is close to subtracting them from themselves.

### Nothing pays extra against a team that is weak at it

Does a strength meeting the matching weakness give more than the two added together?

- **Pushing against a weak transition defense:** push gain +0.080 ± 0.009, rising +0.013 ± 0.008 per standard deviation of weaker transition defense (halves +0.012, +0.013; last season −0.017 ± 0.023). Not there.
- **Offensive rebounding against a weak defensive glass:** one standard deviation of offense is +2.8 points of rebound rate, one of defense +1.2, the product +0.37 ± 0.16. Real and tiny. A crashing team gets its usual gain plus the opponent's usual leak.
- **Stealing against a careless offense:** product 0.00 ± 0.06 points of steal rate.
- **Rim offense against a rim-allowing defense:** rim share product +0.3 ± 0.2, points −0.003 ± 0.003. **Threes against a three-allowing defense:** −0.07 ± 0.13 and 0.000 ± 0.003.
- **Game level** (1,225 games, margin per 100 beyond the two teams' season strength and home court of 1.7 ± 0.4): glass against glass +0.2 ± 0.3; three-point volume against threes allowed +0.1 ± 0.3; free-throw rate against a fouling defense 0.0 ± 0.3; early offense against early offense allowed +0.1 ± 0.3; pace gap −0.2 ± 0.3.
- **Turnover-prone offense against a turnover-forcing defense:** −0.9 ± 0.5 at the game level (halves −1.2, −0.7), the only one near the line, and with seven tried one is expected. Possession by possession it is not there: +0.06 ± 0.08 points of turnover rate and −0.002 ± 0.003 points (last season −0.01 ± 0.27 and +0.005 ± 0.007).

The use of this: a game plan does not need rebuilding for the opponent. The Promising levers are worth the same against everyone, and the opponent's stable leaks (first table) simply add.

### What each team leaves on the table

`team_opportunities.csv`. Three free decisions priced with the full-season effects (two-for-one +0.25, steal push +0.21, pushing after a make −0.12), each against the five best teams at it.

- Most to gain: Chicago 0.43 points a game, Atlanta 0.41, Miami 0.35, Charlotte 0.33, Portland 0.32. Least: Utah 0.07, Brooklyn 0.09, Detroit 0.12.
- Most of it is pushing after the opponent scores: Chicago and Atlanta after 12.3% of makes, Miami 10.4%; Clippers 4.3%, Brooklyn 4.4%, Houston and Denver 4.7%. League 7.1%.
- Two-for-one: Oklahoma City 50%; Charlotte 12%, Milwaukee 14%, Indiana 16%, Denver 17%, Lakers 19%. Always taking it gains about 0.2 a game (Denver 0.28). Only partly a team trait (even-odd 0.37).
- Steal push rates are bunched (68% to 81%); little left there.
- These sit on top of the bigger items: bodies on the glass, the reset, the missed-free-throw crash, and stolen turnovers (1.55 each; 4.9 to 9.1 a game).

---

## Game theory (s6)

What happens when the other side answers, and what a decision is worth in wins. `code/gametheory.py`, `results/gametheory/summary.json`. This season unless noted.

### Each finding as a game

| finding | who chooses | can the other side answer? | what the data says |
|---|---|---|---|
| Crash the glass | Offense: bodies to the miss. Defense: bodies home, or leak out. | Yes | The answer does not pay. Crash is best whatever the defense does; staying home is best whatever the offense does. |
| Two-for-one, no reset, shot timing | Offense against the clock | No | Not games. Take the first good shot. |
| Tougher defender on a star | Defense assigns. Star and teammates split shots. | Yes | Already answered: shots move until the star's shot is worth what it always is. |
| Fouling when behind | Trailing team: when and whom | Leader picks who holds the ball | Timing is about right. Whom is worth more than when. |
| Fouling when up three | Leader | Trailer picks the shot | Defending is at least as good. |
| Player in foul trouble | Coach: sit or play. Opponent: attack or not. | Yes | Playing him is better whatever the opponent does. Numbers under Foul trouble. |
| Hot shooter | Shooter picks the shot. Defense picks coverage. | Yes | Next three is farther and more often off the dribble, and goes in a little less. Nothing to gain for either side. Numbers under The hot hand. |
| Play after a timeout | Both benches set up | Yes | The defense sets up too. Less than flow offense. |
| "They are bad at X" | Game plan | — | Nothing multiplies, so the best plan does not depend on the opponent's weakness. Scout what they allow. |
| Houston free throws, cold shooters, late free throws | Nobody | Only through whom to foul | Inputs to the fouling decision. |

### The crash against the leak-out

2,444 team-games, offense's team and defense's team both held fixed, per standard deviation inside a team (offense 0.124 bodies per miss around 0.41; defense 0.219 around 0.96).

| | offensive rebound rate | offense's net rating per 100 |
|---|---|---|
| Offense sends more bodies | +5.3 points | +2.41 ± 0.38 (halves +1.70, +3.25) |
| Defense keeps more bodies home | −4.5 points | −0.74 ± 0.29 (halves −0.59, −1.03) |
| Both at once, beyond the sum | +0.2 ± 0.1 | −0.54 ± 0.31 |

- What the defense scores after its own rebound does not move with how hard the offense crashed (+0.006 ± 0.007) or with how many of its own bodies stayed home (−0.001 ± 0.006).
- When the defense runs more after its rebounds (51% now), the crashing team's net rating is +0.91 ± 0.30 per standard deviation (halves +0.93, +0.97). Running is worse for the team that runs.
- The two sides' body counts move together (correlation 0.55), partly because both count players near the same ball. That is why they are estimated together.

The game, each side one standard deviation up or down, payoff is the offense's net rating per 100:

| | defense stays home | defense leaks out |
|---|---|---|
| Offense crashes | +1.1 | +3.7 |
| Offense holds back | −2.6 | −2.2 |

- Crashing is better in both columns (by +3.7 and +5.9). Staying home is better for the defense in both rows (leaking costs it 2.6 if the offense crashes, 0.4 if not).
- One answer, no mixing: crash, and stay home. The same table in points per miss gives the same answer.
- Break-even for the counter: one standard deviation more crashing is +2.4 per 100. The defense starts 27.1 possessions per 100 from its own rebound, so it needs 0.089 more on every one. Pushing one now gains 0.055; pushing all of them instead of half would add 0.72 per 100. The counter cannot pay for the crash.
- Left open: theory says every offense should already crash, and they do not. Either coaches price a transition cost that is not there, or there is a cost outside these columns (fouls, legs over a season). The estimates are game-to-game differences inside a team, not something a coach assigned at random.

### Shot timing as a stopping problem

The rule: shoot when the shot in front of you is worth more than the rest of the possession. 101,614 half-court possessions after a made basket, made free throw or dead-ball turnover, no timeout, 1.131 overall.

| seconds into the possession | share that shoot here | a shot here scores | waiting scores | a long two here | a three here |
|---|---|---|---|---|---|
| 6–9 | 5% | 1.42 | 1.12 | 1.27 | 1.32 |
| 9–12 | 14% | 1.35 | 1.10 | 1.17 | 1.25 |
| 12–15 | 25% | 1.33 | 1.07 | 1.12 | 1.31 |
| 15–18 | 34% | 1.29 | 1.04 | 1.11 | 1.27 |
| 18–21 | 41% | 1.29 | 0.99 | 1.09 | 1.31 |
| 21 or more | 86% | 1.21 | 0.37 | 1.01 | 1.25 |

- "Waiting" is everything that happens if the ball is not shot in that window, turnovers included. It falls about 0.01 points a second from 6 to 21.
- The three is worth 0.15 to 0.31 more than waiting at every point up to 21 seconds (far more after), both halves; 0.10 to 0.33 in last season's sample from 6 seconds on. It never gets better by waiting: 1.25 to 1.32 throughout.
- The weakest shot teams take, the two from outside 4 feet, is 0.05 to 0.10 above waiting from 12 seconds on (both halves; last season +0.06 to +0.07). Turnovers that come from trying to get a shot are counted against waiting, worth about 0.04, so the long two is roughly level with waiting. That is what stopping at the right time looks like.
- So the average team is not badly mistimed at the margin. The price: a second of half-court clock costs about 0.01 points, and a three of the kind teams already take is never worth passing up. Same result as items 3 and 4 and the end-of-quarter hold.
- These are the shots that were taken. A shot that was passed up may have been worse.

### A win-probability model for the fourth quarter

- The league's endpoint is empty, so this is fitted here: the chance the team with the ball wins, from margin and seconds left, on 39,952 possession starts in the 4th and overtime with the margin inside 15.
- Off by 1.8 points on average across margin-by-time cells.
- Weakest where it is needed: at 15 to 30 seconds it gives the team trailing by 1 to 3 a 26% chance against 20% actual, and the team leading by 1 to 3 86% against 93%.
- Late-game numbers below are good to a few points of win probability, not better.

### Behind late: when to foul, and whom

What teams do now, share of the leader's possessions fouled inside 6 seconds:

| seconds left | lead of 1–3 | lead of 4–6 |
|---|---|---|
| 0–10 | 87% | 76% |
| 10–20 | 70% | 67% |
| 20–30 | 36% | 56% |
| 30–45 | 8% | 28% |
| 45–60 | 2% | 9% |

The model compares fouling at once with defending (the leader's unfouled possessions run 18.4 seconds and score 1.10). Seconds left at which fouling becomes better:

| down | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| 78% shooter | 24 | 26 | 30 | 37 | 44 | 53 |
| 68% shooter | 26 | 32 | 42 | 54 | 68 | 75 |

- Down 1 to 3, teams switch to fouling between 30 and 20 seconds. So does the model. No edge.
- Down 4 to 6 the model would foul 10 to 20 seconds sooner. The gain is under half a point of win probability, and the model flatters the trailing team in exactly this range. Not established.
- The plain comparison cannot settle it: with lead and seconds left held fixed, trailing teams that fouled early won 0.9 ± 1.8 points less often (548 possessions, 216 fouled).
- Whom to foul is worth more than when. Ten points of the shooter's free-throw percentage is worth 2.5 to 2.9 points of win probability when down 1, 1.4 to 1.7 down 2, 0.6 to 1.0 down 3.
- Inside 30 seconds every shooter is about 10 points worse than his season number (item 6), so the season percentage understates fouling by that much. A shooter who has just checked in is another 2 points worse.
- For the leader it runs the other way: put the ball in the hands of the best free-throw shooter, and expect less than his season percentage.

### Up three: foul or defend

- Teams down three in the last 24 seconds make 17.6% of their threes (102 attempts).
- On 160 such possessions the trailing team took a three first 47% of the time, went to the line first 29%, and won 8.1%.

| seconds left | leader's win chance if it defends | if it fouls a 78% shooter | if it fouls a 68% shooter |
|---|---|---|---|
| 20 | 0.865 | 0.824 | 0.841 |
| 10 | 0.899 | 0.871 | 0.886 |
| 5 | 0.925 | 0.911 | 0.923 |

- Defending is at least as good at every point, because the three goes in so rarely. Fouling only catches up under 5 seconds against a poor shooter.
- The levels are too low for the leader (model limits above); the comparison between columns is the result.
- Raw counts (s4) agree in direction and are too few to settle it: 108 situations, the leader fouled first in 29. Defended: won 97%, the trailer got a three off 71% of the time. Fouled: won 90%, overtime 14%.

### The star and his defender, as an equilibrium

- If the offense chooses well, it moves shots away from a well-guarded star until his shot is worth what someone else's is. His volume falls and his efficiency does not. That is item 5: attempts −0.021, points per shot +0.005 ± 0.020, teammates pick up +0.023 of the 0.029 he loses.
- Medium scorers do the same and their points per shot go up (+0.044 ± 0.016), which is what dropping your worst shots does.
- For the defense: a stopper's value does not show in the star's percentage, so that is the wrong place to look.
- The assignment matters more than the stopper: the same defender on a role player gives the offense +0.023 ± 0.009 a trip, and a star who gets a defender usually used on lower scorers is worth +0.037 ± 0.008 (with item 5's caveat that those trips may already have been won).

---

## Empty or unusable

Recorded so nobody re-pulls them expecting an answer.

Not available:

- Win probability from the league endpoint (a fitted one is in `gametheory.py`)
- Switches on the matchup box; help defense; playoff player-versus-defender matchups
- Synergy defense for cuts, putbacks, transition, misc
- All-Star game logs
- Which team issued a coach challenge
- A team usage endpoint
- 5-man lineup tables are the API's top 2,000 lineups, not every lineup
- Play-by-play covers 1,228 of 1,230 games

Traps in the data:

- "Possessions after the opponent's timeout" are fragments (28% free-throw trips, 27% turnovers) because the timeout splits a possession. Do not use `o_ppp_after_opp_timeout` or the "opp" row in `set_plays`. (s2)
- The number in a timeout description, "(Full 4 Short 0)" or "(Reg.4 Short 0)", counts timeouts used so far, including challenges, not timeouts left. (s2)
- Free-throw rows have an empty `shot_result`; a miss is a description starting with "MISS". (s3)
- Foul rows name the calling official at the end of the description, e.g. "(J.Goble)". (s3)
- Hustle boxes exist for 766 team-games only, so the hustle section was not rerun. In `team_games.csv`, `speed` is empty, `distance` is in mixed units, and `tov_pct` and `opp_tov_pct` are the same column. (s4)
- Count fouls "so far" at the start of the possession. Counted at the first shot or free throw, the foul that caused the free throws is already in the total and every foul-trouble effect is manufactured. (s5)
- A defender who fouls before the first shot and is pulled is not in the five at the first action. Add him back or his foul drops out of per-player rates. (s5)
- In the 2024–25 possession table `timeout_before_by` is an empty string, not missing, when there was no timeout. `xbase.possessions` fixes it. (s5)
- The first free throw of a pair goes in less often than the second. Compare "first attempt after X" inside first-of-two and second-of-two. (s5)
- The floor is rebuilt for 93% of play-by-play rows this season and 88% of last season's sample (`results/exploit/events_*.pkl`); the rest have a substitution the name matching could not place. (s5)
- At the buzzer a missed shot is followed by a team rebound credited to the offense, so final-second shots look rebounded 62% of the time. (s5)
- A shooter's "own rate" must leave out the shot being judged and the shots that define the streak, or every hot shooter looks cold. The bias is about 2(1 − p)/n: half a point at 250 threes, 2.6 points at 50. (s6)
- In `results/patterns/matchup_pairs.csv`, `off_team` and `def_team` are team points per possession, not teams. The defender's club comes from `league.rosters`. `def_ppp` is what the defender allows to whoever he guards, so it is low for a defender put on non-scorers. (s6)
- A player's foul count goes up in games with a tight whistle, so possessions with him in foul trouble are in the bonus twice as often. Hold the bonus fixed. (s6)
- The fitted win probability overstates the trailing team at 15 to 60 seconds left by up to 7 points. (s6)

---

## What to feed a model, in order

1. Offensive-rebound chances per miss, split by the crasher's position, and the miss being a two or a three.
2. How the possession started (steal, made shot, long miss, short miss), whether the first action came within 8 seconds, and the shot zone if it did.
3. The first 8 seconds after an offensive rebound: putback, kick-out three, floater, or reset.
4. Whether the possession started with 28 to 36 seconds left in the quarter, and whether they went quick.
5. Both teams' rest: back-to-back flags and the rest-day edge. About 2 points a game for a back-to-back.
6. Free throws in the last 30 seconds of a close game: 10 points off the shooter's rate. The prior 90 seconds are normal.
7. Share of opponent shots contested (the one hustle number that is real defense).
8. Offensive-rebound rate on the team's own missed free throws (stable trait, same family as 1).
9. Minutes the opponent has spent in the penalty.
10. A flag for the first possession of a quarter (about 0.1 less).
11. Turnovers split into stolen and dead-ball (1.55 against about 1.35), for both teams. (s5)
12. A flag for the visiting team in Houston: 5 points off free-throw percentage. (s5)
13. Seconds since the shooter checked in: about 2 points off free throws and threes in the first two minutes. (s5)
14. What the opponent's defense allows (rim share, three share, corner-three share, turnovers forced, free-throw trips, offensive rebounds, early offense after its misses), added to the team's own tendencies. No interaction terms. (s5)
15. Decisions in the last minute scored in win probability, not points: margin and seconds left, with the shooter's free-throw rate cut 10 points inside 30 seconds. (s6)
16. The star's defender in two parts: how far he holds scorers below their own rate (moves the star's shots, not the trip), and whether he is usually put on lower scorers (the trip is worth about 0.04 more). (s6)

Do not feed (checked; did not move the score on their own):

- Matchup identity, lineup composition, timeout calls, 4th-quarter pace, the hot hand.
- Who grabbed the defensive rebound, whether the rebound followed a block.
- The referee crew, home/away foul differences, scoring runs, the previous game's result.
- Deflections or box-outs on top of turnovers and misses.
- (s5) A defense's points allowed by situation (after steals, in transition, at the rim) once its overall rating is in; the number of bigs on the floor; how long a five has been out; whether a defender is in foul trouble; quarter-by-quarter team splits; the arena (other than Houston's free throws); whether the last basket was a three.
- (s6) A crash-by-leak-out interaction (−0.54 ± 0.31; the main effects carry it). The defense's pace after its own rebound as an answer to crashing.
