# What we found in the 2025–26 NBA data

Short version, 30 Nov 2026. Every split, sample size and last-season number is in `FINDINGS.md`.

- **This season:** 1,228 games of play-by-play (246,709 possessions). **Last season:** a 153-game sample of 2024–25.
- The other 1,074 games of 2024–25 are downloaded and not yet looked at. They are held for the test in `PREREGISTRATION_2026-27.md`.
- ± is one standard error. Points are per possession unless it says a game or per 100. "Push" means the first action comes within 8 seconds. Garbage time is dropped.
- (s2)–(s6) mark the later sweeps: `more.py`, `more2.py`, `more3.py`, `exploit1–3.py`, `gametheory.py`. Results are in `results/`.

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

---

## Promising

### 1. Crash the offensive glass

- One extra body within 3.5 feet of a miss, within a team: net rating **+18.1 ± 2.4** per 100 (last season +22 ± 8).
- The defense and the opponent's fast breaks are a wash (−0.9 ± 1.8, +0.4 ± 1.0).
- A normal swing inside a team is 0.13 bodies per miss, about 2 points a game.
- The defense cannot answer by leaking out (see Game theory).
- Who goes: the closest body is a big 60% of the time, a forward 27%, a guard 12%. Missed threes rebound evenly across positions. Guard crashes show no defensive cost (+3.0 ± 3.6).
- Furthest below the best crashers (first 388 games): Oklahoma City, Sacramento, Indiana, Boston, Washington, Milwaukee. Already there: Houston, Portland, Charlotte, Utah.
- **Missed free throws (s4):** the shooting team rebounds 13.6%. A stable team trait: Charlotte 27%, Portland 26%; New Orleans 7%, Cleveland 8%. Going from 8% to 26% is about 0.45 points a game, with no transition cost.

### 2. Push after a steal. Do not push after they score.

| possession starts with | this season | last season |
|---|---|---|
| Steal | +0.21 (1.39 vs 1.18) | +0.33 |
| Opponent scores | −0.12 (1.01 vs 1.13) | −0.17 |
| Rebound of a long miss | +0.03 | +0.01 |
| Rebound of a miss inside 10 feet | +0.10 | +0.02, a tie |

- The early layup is what pays: 1.73 after a steal, 1.59 after a short miss. Reaching the line within 8 seconds: 1.62.
- Teams push after 73% of steals and 7% of makes. Stopping the bad push is about 0.4 points a game.
- The steal push holds in the 4th quarter (+0.19) and is the same at every opponent crash rate.

### 3. After your own miss, do not reset the offense

| what they do next | 2025–26 | 2024–25 | share |
|---|---|---|---|
| Put it back within 3 seconds | 1.52 | 1.45 | 26% |
| Another rim shot within 8 seconds | 1.50 | 1.52 | 4% |
| Kick-out three within 8 seconds | 1.36 | 1.33 | 19% |
| Quick floater or mid-range two | 1.17 | 1.12 | 9% |
| Reset, more than 8 seconds | 1.17 | 1.12 | 10% |

- Shots with 12 to 16 seconds used score 0.96. A kick-out three beats resetting by about 0.2.
- Reset most: Charlotte 15%, Golden State 13%, Boston 13%. Least: Washington 5%, Utah 8%, New Orleans 8%.

### 4. Take the two-for-one

- Possessions starting 28 to 36 seconds left in quarters 1–3. Teams go quick only 27% of the time.
- Net points for the rest of the quarter: +0.68 quick, +0.43 held. Gap **+0.25 ± 0.09** (last season +0.39).
- About one chance per team per game. Oklahoma City takes it 50%; Charlotte 12%, Milwaukee 14%, Indiana 16%, Lakers 19%.

### 5. A tougher defender takes a star's shots, not the team's points

- Against a defender who holds scorers below their rate (per standard deviation, s6): the star's attempts −0.021 ± 0.002, his points −0.029, his points per shot +0.005 ± 0.020, teammates +0.023, team **−0.006 ± 0.007**.
- Teammates make up about four fifths of what the star loses. A normal gap between defenders is about 3 points on his line over a game.
- A good defender on a role player is a gift to the offense: +0.023 ± 0.009 a trip.
- Candidate, not a finding: a star guarded by someone usually put on lower scorers is worth +0.037 ± 0.008 a trip. Probably switches, so the trip may already have been won.

### 6. Free throws in the last 30 seconds of a close game go in 10 points less often (s3)

- 4th or overtime, within 3, each shot against the same shooter's rate elsewhere: under 10 seconds **−10.2 ± 2.2**, 10 to 30 seconds −9.1 ± 2.7. From 30 to 120 seconds, normal.
- Last season: −3.6 ± 4.9 on 84 attempts. Same direction, too few.
- Not deliberate missing: the leading team drops most (−7.4 ± 1.7). Every tier of shooter drops.
- Placebos are flat: quarters 1–3, blowouts, and three to five minutes left.
- If you are fouling while trailing inside 30 seconds, take 10 points off the shooter's rate.

### 7. Visiting teams miss free throws in Houston (s5)

- Against the same shooters' rate elsewhere: **−4.9 ± 1.5**, the lowest of 30 arenas. Last season −7.0 ± 3.6 in the sample and −3.6 in the full team logs.
- Same in quarters 1–3 and the 4th. Houston's own shooters are normal at home, so it is not the rims.
- About one point a game in every Houston home game. Cause unknown.
- Caveat: the worst of 30 arenas is about −3 by luck, and both seasons were looked at when Houston was picked. A third season is the real test. Arenas in general are not a thing.

---

## Smaller, real, not a priority

- **The bonus.** Being in the penalty is worth +0.028 a possession. Each extra minute is +0.16 ± 0.07 net rating; maybe half a point a game at the extremes.
- **Foul trouble: leave him in (s2, s5, s6).** He fouls 60% less. The defense gives up the same (−0.003 ± 0.011) and the offense is no worse (+0.020 ± 0.011). Opponents attack the rim more and gain nothing. Sitting a starter with two first-quarter fouls costs about 2 minutes and prevents no foul-outs (4.5% sat, 3.6% stayed).
- **First possession of a quarter (s2).** Scores 1.02 to 1.09 against 1.13 for other dead-ball starts. About 0.3 points a game left on the table.
- **Plays after a timeout (s2).** 1.08 against 1.13 for other dead-ball starts. They do not beat flow offense.
- **Cold off the bench (s5).** Free throws −2.2 ± 0.6 in the first two minutes after checking in; threes −2.6 ± 0.8 in the first 45 seconds. About 0.3 points a game. A tiebreaker on whom to foul.
- **After an offensive substitution (s5).** The first two trips score −0.049 ± 0.014 (last season −0.069 ± 0.042). New defenders show no drop. Not established.
- **End-of-quarter hold (s5).** Shooting in the final second nets 0.79; shooting with 4 to 6 seconds left nets 1.23 ± 0.11. Not confirmed last season. A lean: do not treat the buzzer as the target.
- **Discipline points (s2).** Teams give away about 2.0 points a game (shot-clock violations, technicals, fouls on three-point shooters). It did not track winning.
- **Challenges.** 0.71 per team-game, won 65%. The data does not say which team challenged.
- **Unused timeouts (s2).** 0.82 left on average in close games; Houston 1.6. No measured cost.

## Known already, confirmed here

- **Rest (s3).** A back-to-back costs about 2 points (−1.7 ± 0.8 this season, −3.1 ± 0.9 last). Home court is 1.7. The fatigue shows as offense, not pace or effort.
- **Contested shots (s4).** The one hustle stat that is real defense: +1.7 ± 0.5 net per standard deviation. Deflections, box-outs and charges are turnovers and misses counted twice. Screen assists net zero.
- **Turnover cost (s5).** Stolen 1.55, dead-ball 1.30 to 1.39. Turnovers stolen a game: Boston 4.9, Portland 9.1. A stable trait, and it adds with the opponent's stealing; nothing multiplies.
- **Next possession (s5).** The opponent scores 1.34 after a steal, 1.19 after a defensive rebound, 1.13 after a made basket. A miss after an offensive rebound costs no more than any other miss.

---

## Dead ends

Checked; they do not move the score, or the data cannot say.

**Pushing and pace**

- Pushing after a short miss as a rule: +0.12 this season, +0.02 last.
- Who grabs the defensive rebound (s3): push after a guard's rebound +0.08 ± 0.02, last season −0.02.
- Pushing after a block (s3): +0.03 ± 0.02, halves disagree.
- Pushing after a missed free throw (s3): −0.09 ± 0.06. Lean against.
- Answering a three with a three (s5): −0.002 ± 0.009.
- "One guard always stays back": no measurable cost to a guard crashing.
- Tired fives (s5): the fives that stay out are the starters; cannot separate tired from good.

**Late game and the clock**

- Slowing down or milking the clock with a lead (s2): the win rate is the same either way (91%; 80.5% against 80.0%).
- Clutch offense in general (s2): 1.15 against 1.16 normally.
- Timeouts to stop a run: nothing, inside the noise.
- Take fouls: the possession is worth about what the break was.
- The foul to give (s5): −0.07 ± 0.09. Too few.
- Heaves: the rule change fixed it; 89% already shoot.
- Icing the shooter (s2): −1.6 ± 1.4.
- Fouling up three (s4): too few cases by count; see Game theory.

**Matchups, lineups, size**

- Defender stint length: an artifact of transition possessions.
- Lineups built around the opponent's stopper: a star is worth the same with him on or off.
- Attacking a defender in foul trouble (s5): more rim attempts, same points.
- Size against size (s5): two bigs against one +0.011 ± 0.013. Size moves where shots come from, not the score.
- "They are bad at X" and strength against weakness (s5): see the next section.
- Third-quarter teams, bench windows (s2, s5): no part of the game a team is reliably better or worse in.

**Streaks, momentum, schedule**

- The hot hand (s2, corrected s6): after two made threes, −1.9 ± 0.5 against the shooter's other threes; last season +0.5 ± 1.7. After two misses, +0.2 ± 0.4. The next three is 0.8 feet farther out and more often off the dribble, which explains about a tenth of the drop. The first numbers written (−2.3, and +3.2 for cold shooters last season) had a biased baseline. No hot hand, no cold hand.
- Momentum (s4): after an 8-point run the next six possessions net +0.07 ± 0.08.
- Letdown and bounce-back games (s4): the last game tells you nothing once you know the team.
- Back-to-back shooting (s5): the rest penalty is not one shot type.

**Officials and buildings**

- Home whistle (s3): fouls 16.7 against 17.0. There is none.
- Referees (s3): individual call rates are stable, but crew assignment does not move the score (+0.09 ± 0.42 points).
- Arenas other than Houston (s5): the spread is about what noise gives.

**Came back empty:** switches, help defense, playoff matchups, Synergy defense, the league's win probability, which team challenged.

---

## Opponent-specific edges (s5)

- **What repeats about a defense is what it allows, not how well it defends it.** Rim share, three share, corner-three share, turnovers forced, free-throw trips and offensive rebounds allowed all carry over to left-out games (0.70 to 0.91).
- **Points allowed in one situation do not repeat** beyond overall defense (carry-over 0.04 to 0.25): after steals, in transition, at the rim, late clock. "They are bad in transition" is overall defense plus noise.
- **Nothing multiplies.** Pushing against a weak transition defense, crashing against a weak glass, stealing from a careless offense, threes against a three-allowing defense: each side's effect adds and the product is zero or tiny (glass +0.37 ± 0.16 points of rebound rate). A game plan does not need rebuilding for the opponent.
- **Ends of the scouting table.** Rim attempts allowed: Boston 27%, Brooklyn and Chicago 39%. Threes allowed: Minnesota 37.5%, Utah, Boston, New Orleans, New York 46%. Turnovers forced: Oklahoma City 17.0%, Denver 11.7%. Offensive rebounds given: Washington, Memphis, Philadelphia 32%, Denver 26%. Every team is in `results/exploit/team_weaknesses.csv`.
- **What each team leaves on the table** (two-for-one, steal push, no push after a make): Chicago 0.43 points a game, Atlanta 0.41, Miami 0.35, Charlotte 0.33, Portland 0.32; Utah 0.07, Brooklyn 0.09. Most of it is pushing after the opponent scores. `team_opportunities.csv`.

---

## Game theory (s6)

What happens when the other side answers.

**Crash against leak-out.** Payoff is the offense's net rating per 100, each side one standard deviation up or down:

| | defense stays home | defense leaks out |
|---|---|---|
| Offense crashes | +1.1 | +3.7 |
| Offense holds back | −2.6 | −2.2 |

- Crashing is best whatever the defense does (+2.41 ± 0.38 per standard deviation). Staying home is best whatever the offense does. No mixing.
- What the defense scores after its rebound does not move with how hard the offense crashed (+0.006 ± 0.007).
- To cancel the crash the defense needs 0.089 more on every defensive rebound. Pushing gains 0.055.
- Left open: why teams do not already crash more. The estimates are game-to-game differences, not assigned by a coach.

**Shot timing.** On 101,614 half-court possessions, waiting is worth 1.12 at 6 seconds and falls about 0.01 a second. A three is worth 1.25 to 1.32 at every point, always 0.15 to 0.31 more than waiting. The long two is about level with waiting, so teams are not badly mistimed; a three is never worth passing up to run more offense.

**Win-probability model.** Fitted on 39,952 late possessions; off by 1.8 points on average and by up to 7 for the trailing team at 15 to 60 seconds. Late-game numbers are good to a few points.

**Behind late: when to foul, and whom.** Seconds left at which fouling becomes better than defending:

| down | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| 78% shooter | 24 | 26 | 30 | 37 | 44 | 53 |
| 68% shooter | 26 | 32 | 42 | 54 | 68 | 75 |

- Down 1 to 3, teams already start fouling between 30 and 20 seconds. No edge in timing.
- Down 4 to 6 the model would foul 10 to 20 seconds sooner. Under half a point of win probability; not established.
- Whom to foul matters more: 10 points of free-throw percentage is worth 2.5 to 2.9 points of win probability down 1, 1.4 to 1.7 down 2, 0.6 to 1.0 down 3. Use the shooter's rate minus 10 (item 6).

**Up three: defend.** Teams down three in the last 24 seconds make 17.6% of their threes. The leader's win chance at 10 seconds: 0.899 defending, 0.871 fouling a 78% shooter. Fouling only catches up under 5 seconds against a poor shooter.

**Star and defender.** Already an equilibrium: shots move to teammates until the star's shot is worth what it always is (item 5). A stopper's value does not show in the star's percentage. The assignment matters more than the stopper.

**Foul trouble, the hot shooter, after-timeout plays.** In each the other side's answer cancels it: playing him is best whatever the opponent does, the hot shooter takes a harder shot, and the defense sets up too.

---

## Traps in the data

- Count fouls "so far" at the start of the possession, and add back a fouler who was pulled before the first shot. (s5)
- A shooter's "own rate" must leave out the shot being judged and the shots that define the streak. (s6)
- Possessions with a player in foul trouble are in the bonus twice as often. Hold the bonus fixed. (s6)
- The first free throw of a pair goes in less often than the second. (s5)
- "Possessions after the opponent's timeout" are fragments. Do not use them. (s2)
- Free-throw misses are descriptions starting with "MISS"; the timeout number counts timeouts used, not left. (s2, s3)
- Buzzer misses are credited as offensive team rebounds. (s5)
- In `matchup_pairs.csv`, `off_team` and `def_team` are points per possession, not teams. (s6)
- Hustle boxes cover 766 team-games only. 5-man lineup tables are the top 2,000 only.
- The rest, including column-level notes, are in `FINDINGS.md`.

---

## What to feed a model, in order

1. Offensive-rebound chances per miss, by the crasher's position and whether the miss was a two or a three.
2. How the possession started and whether the first action came within 8 seconds.
3. The first 8 seconds after an offensive rebound: putback, kick-out three, floater, or reset.
4. Possession started 28 to 36 seconds left in the quarter, and whether they went quick.
5. Rest: back-to-back flags and the rest-day edge.
6. Free throws in the last 30 seconds of a close game: 10 points off.
7. Share of opponent shots contested.
8. Offensive-rebound rate on the team's own missed free throws.
9. Minutes the opponent has spent in the penalty.
10. First possession of a quarter (about 0.1 less).
11. Turnovers split into stolen and dead-ball.
12. Visiting team in Houston: 5 points off free-throw percentage.
13. Seconds since the shooter checked in: about 2 points off inside two minutes.
14. What the opponent's defense allows, added to the team's own tendencies. No interaction terms.
15. Last-minute decisions scored in win probability, not points.
16. The star's defender in two parts: holds scorers below their rate, and is usually put on lower scorers.

**Do not feed:** matchup identity, lineup composition, timeout calls, 4th-quarter pace, the hot hand, who grabbed the rebound, blocks, the referee crew, home/away fouls, scoring runs, the previous game, deflections or box-outs, a defense's points allowed by situation, the number of bigs, how long a five has been out, foul trouble, quarter splits, the arena (other than Houston), a crash-by-leak-out interaction.
