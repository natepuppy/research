# What we found in the 2025–26 NBA data

Written 29 Oct 2026. Rerun on the full 2025–26 season on 30 Oct. Sweep 5 (opponent-specific and on-floor edges) added 20 Nov. Sweep 6 (game theory: what happens when the other side answers, and what each decision is worth in wins) added 20 Nov. Numbers are from the local `nba` database.

Samples:

- This season, play-by-play: 1,228 of 1,230 regular-season games (246,709 possessions). Two games have no play-by-play. League tables cover the full season. Hustle, defensive, and matchup boxes exist for 766 team-games only; the backfilled games are marked `partial` and do not have them.
- Last season check: 153 games spread across 2024–25, plus the full-season team tables. Schema `s2425`. The rest of 2024–25 (about 1,077 games) started downloading on 20 Nov with `code/pull_2425_full.py`; every 2024–25 number in this file is still the 153-game sample, and `results/exploit/*_s2425.pkl` are frozen at it until rebuilt.
- "Both halves" means even-numbered games and odd-numbered games, estimated separately.
- Garbage time is dropped unless noted: last 3 minutes of the 4th or later, or a lead bigger than 20.

Code and outputs live under `research/archibald/basketball/`: `code/scoreboard.py`, `code/unset.py`, `code/early_shots.py`, `code/act.py`, `code/levers.py`, `code/more.py`, `code/more2.py`, `code/more3.py`, `code/matchup_patterns.py`, `code/lineups.py`, and for sweep 5 `code/xbase.py`, `code/exploit1.py`, `code/exploit2.py`, `code/exploit3.py`, and for sweep 6 `code/gametheory.py`. Results are in `results/` (`results/levers/summary.json`, `more.json`, `more2.json`, `more3.json`, and the `*_2425.json` checks; sweep 5 is in `results/exploit/`: `exploit1.json`, `exploit2.json`, `exploit3.json`, `team_weaknesses.csv`, `team_opportunities.csv`; sweep 6 is `results/gametheory/summary.json`). The 2026–27 test plan is `PREREGISTRATION_2026-27.md`. The draft memo for Professor Archibald is `MEMO_ARCHIBALD_draft.md`.

Sections: Promising, Smaller but real, Known and confirmed, Dead ends, Opponent-specific and on-floor edges, Game theory, Empty or unusable, What to feed a model. Items added in the later sweeps on 29 Oct are marked **(sweep 2)**, **(sweep 3)**, **(sweep 4)**. Sweep 2 is `more.py` (set plays, discipline, foul trouble, bench windows, hot hand, icing, timeouts, clutch clock). Sweep 3 is `more2.py` (who rebounds, blocks, missed free throws, rest, clutch free throws, home whistle, referees). Sweep 4 is `more3.py` (hustle, missed-free-throw rebounds, momentum, letdown games, fouling up three). **(sweep 5)** is the 20 Nov pass: `exploit1.py` (what the next possession is worth, turnover costs, answering a three, end-of-quarter shots, fouls to give, arenas, back-to-back shooting), `exploit2.py` (who is on the floor: foul trouble, cold shooters, substitutions, size, tired fives) and `exploit3.py` (what is specific to an opponent, matchup interactions, per-team sheets). Sweep 5 has its own section, "Opponent-specific and on-floor edges", after the dead ends it adds to. **(sweep 6)** is `gametheory.py`, also 20 Nov, with its own section, "Game theory". It corrected two earlier entries: the hot hand (the baseline was biased) and item 5 (a fairer measure of a tough defender).

Full-season rerun (`scoreboard.py`, then `levers.py`, `more.py`, `more2.py`, `more3.py`) is what the numbers below use, except the 2024–25 checks and the hustle boxes, which the backfill did not pull.

---

## Promising

Ranked by how much they move the score and how well they held up.

### 1. Crash the offensive glass

The biggest one. Sending more bodies within 3.5 feet of a miss buys rebounds and points, and does not show up as fast-break points the other way.

On 2,444 team-games this season, within a team, one extra body per miss:

- Offensive rebound rate +0.24
- Offensive rating +17.3 per 100 possessions
- Defensive rating −0.9 ± 1.8 (a wash)
- Opponent fast-break points +0.4 ± 1.0 per 100 (a wash)
- Net rating +18.1 ± 2.4. The two halves were +15.6 and +20.7

A one-standard-deviation swing inside a team is 0.13 bodies per miss, about 2 points a game. Across all 30 teams, both seasons, more offensive-rebound chances track second-chance points at about 0.9. The "crashing teams also defend better" pattern from this season's team table did not show up last season. Treat the defense as a wash.

Last season's game sample (within team) was even larger on offense: net +22 ± 8, opponent fast breaks −1.5 ± 3.5.

Who should go:

- The closest body is a big 60% of the time, a forward 27%, a guard 12%.
- Bigs, forwards, and guards each convert chances into rebounds. Bigs convert best.
- On misses at the rim, the offensive rebound goes to a big 44% of the time. On missed threes it splits evenly: guards 34%, bigs 32%, forwards 32%.
- A guard as the second body near the ball did not hurt the defense (−0.05 ± 0.89) and added a little to the rebound rate.
- More guard crashes do not show a defensive cost on the full season (+3.0 ± 3.6, and the two halves go opposite ways, +8.6 and −1.9). The earlier cuts pointed the wrong way for guards (+7.4 ± 5.7 on the first 388 games, +14.6 ± 11.9 last season) but none of them clear the noise.

Teams furthest below the top quarter of big-and-forward crashing, in the first 388 games: Oklahoma City, Sacramento, Indiana, Boston, Washington, Milwaukee. Already there: Houston, Portland, Charlotte, Utah.

**The missed free throw is the cheapest crash. (sweep 4)** 4.5 last-of-trip free throws a game are missed (end-game deliberate misses dropped). On the full season the shooting team gets the rebound 13.6% of the time (halves 14.3% and 12.9%). Teams differ and the difference is stable (split-half correlation 0.69): Charlotte 27%, Portland 26%, Houston 21%, Minnesota 20%, Phoenix 19%; New Orleans 7%, Cleveland 8%, Denver 9%, Atlanta 9%, Oklahoma City 9%. The 1.15 points scored after the rebound, and the defensive ranking (Minnesota and Houston 8%, Clippers 20%), were measured on the first 665 games and not rerun. It is the same trait as the general crash (correlation 0.65 with team offensive-rebound rate on that sample). Going from 8% to 26% on your own 2.25 misses a game is about 0.45 points a game, and there is no transition cost: pushing after a missed-free-throw rebound scores −0.05 ± 0.05 on the full season.

### 2. Push after a steal. Do not push after they score.

"Push" means the first action of the possession comes within 8 seconds.

| how the possession starts | this season, full | last season |
|---|---|---|
| Steal | +0.21 (1.39 vs 1.18). Halves +0.19 and +0.24. | +0.33 (1.42 vs 1.10) |
| Opponent scores | −0.12 (1.01 vs 1.13). Halves −0.15 and −0.10. | −0.17 (0.95 vs 1.11) |
| Rebound of a miss from far out | +0.03. Both halves small and positive. | +0.01 |
| Rebound of a miss inside 10 feet | +0.10. Halves +0.12 and +0.07. | +0.02. A tie. Do not treat as a rule. |

The early layup is the shot that pays: 1.73 after a steal (same as last season), 1.59 after a short miss. A three after a steal is 1.36. A floater or pull-up two after a steal is 1.28 against 1.18 for walking it up, both halves the same direction, and it does not clear the noise. It is not a rule, and it is not worse.

Some of the value is a foul, not a shot. Possessions that reach the free-throw line within 8 seconds score 1.62.

Teams already push after 73% of steals, and only 7% of possessions after a make (about 3 of those a game). Stopping the bad push is worth about 0.4 points a game.

The steal-push gain stays large in the 4th quarter (+0.19, push rate 70%; +0.39 last season). After a defensive rebound the 4th-quarter push is +0.09 on the full season and was slightly negative last season, so no claim there.

Pushing is not more valuable against teams that crash a lot. The gain is about the same at every opponent crash rate.

### 3. After your own miss, do not reset the offense

The shot clock only goes back to 14 seconds, so "run a play" means shooting late. What the rest of the possession scores, both seasons:

| what they do next | 2025–26 | 2024–25 | share this season |
|---|---|---|---|
| Put it back within 3 seconds | 1.52 | 1.45 | 26% |
| Another rim shot within 8 seconds | 1.50 | 1.52 | 4% |
| Kick-out three within 8 seconds | 1.36 | 1.33 | 19% |
| Quick floater or mid-range two | 1.17 | 1.12 | 9% |
| Reset, more than 8 seconds | 1.17 | 1.12 | 10% |

The late part of a reset is the bad part: shots with 12 to 16 seconds used score 0.96 this season and 0.86 last season. A kick-out three at a normal 37% beats resetting by about 0.2 points. The full season did not move these.

Teams that reset most: Charlotte 15%, Golden State 13%, Boston 13%, Houston 12%, Clippers 12%. Least: Washington 5%, Utah 8%, New Orleans 8%. Worth roughly 0.1 to 0.3 points a game.

### 4. Take the two-for-one

Possessions that start with 28 to 36 seconds left in the first three quarters. Teams go quick (first action within 8 seconds) only 27% of the time.

Rest of the quarter, their points minus the opponent's:

- This season, full: +0.68 if they go quick, +0.43 if they hold it (+0.25 ± 0.09, 2,267 chances). Both halves are clear: +0.23 and +0.28. The weak half from the first 665 games filled in.
- Last season: +0.65 vs +0.26 (+0.39, 279 chances).

The held possession itself is a bad shot: 1.11 points this season, 0.94 last season, against 1.34 and 1.04 for the quick one. About one chance per team per game, so roughly 0.25 points a game for a team that never takes it. Oklahoma City takes it 50% of the time. Charlotte 12%, Milwaukee 14%, Indiana 16%, Lakers 19%.

### 5. A tougher defender takes a star's shots, not the team's points

On 5,624 regular-season matchup pairs with at least 30 possessions. Tracked matchup time covers about 37% of minutes, and "minutes guarded" and "possessions attacked" are the same split.

Against a defender who usually gives up less, a star shoots less and his own line drops. A normal gap between defenders is about 3 points on his line over a game he plays. A very large gap is about 9. His shooting percentage stays where it usually is. The team's points on those same trips do not follow him down. Someone else takes the shot. Medium scorers move less. Role players barely move.

The defender explains about 10% of the variance in a star's points and 18% of the variance in his attempt rate, after his own season rate.

**Rechecked with a fairer measure of "tougher". (sweep 6)** "Usually gives up less" above mixes two things: a defender who holds scorers below their own rate, and a defender who is mostly put on players who do not score. Separated, with the defender's club held fixed (defenders with 150 or more other tracked possessions; 1,389 star pairs), per standard deviation:

- Against a defender who holds scorers below their rate: the star's attempts −0.021 ± 0.002 per possession (of 0.200), his points −0.029 ± 0.004 (of 0.265), his points per shot +0.005 ± 0.020, his teammates' points +0.023 ± 0.006, the team's points −0.006 ± 0.007 (the two halves of defenders: −0.006 and −0.002). So the heading stands: about four fifths of what the star loses is made up by teammates and the rest is inside the noise. Without holding the defender's club fixed the team is at −0.014 ± 0.007, which is tough defenders playing on good defenses.
- Against a defender who is usually put on lower scorers: the star shoots more (+0.010 ± 0.003), scores more (+0.013 ± 0.005), his teammates score more (+0.024 ± 0.007) and the team is +0.037 ± 0.008 per possession. This is the larger number. It is most likely a switch or a cross-match, so it may measure the possessions where the offense had already got what it wanted, not what hunting that defender is worth. A candidate, not a finding. Medium scorers: +0.010 ± 0.005. Role players: +0.005 ± 0.008.
- A good individual defender on a role player is a gift: the team scores +0.023 ± 0.009 more on those trips (halves +0.027 and +0.037), and +0.009 ± 0.005 when he is on a medium scorer.

### 6. Free throws in the last 30 seconds of a close game go in 10 points less often **(sweep 3, full season)**

Last two minutes of the 4th or overtime, score within 3, looked like a 7-point drop on the first 665 games. On the full season the drop is real and it is the last 30 seconds, not the whole two minutes. Each free throw is compared with the same shooter's rate on all his other free throws (players with 20 or more).

- Last two minutes, within 3: −5.6 ± 1.2 (1,212 attempts). Halves −5.4 and −5.7.
- Split by time left: under 10 seconds −10.2 ± 2.2 (421), 10 to 30 seconds −9.1 ± 2.7 (258), 30 to 60 seconds −0.9 ± 2.9, 60 to 120 seconds +0.4 ± 2.1. The first 90 seconds of the two-minute window are normal. The last 30 seconds are not.
- Last season sample: −3.6 ± 4.9 (84 attempts). Same direction, too few to say more.
- It is not deliberate missing by the trailing team. The leading team drops the most: −7.4 ± 1.7 (673 attempts). The trailing team is −5.0 ± 2.0.
- Every tier of shooter drops: under 70% −6, 70–80% −5, 80–90% −5, over 90% −11.
- Placebos, full season: the same players in quarters 1–3 are at +0.1 ± 0.2. Last two minutes of a blowout, −0.1 ± 1.4 (839 attempts). Three to five minutes left, within 5, 0.0 ± 1.1 (1,272 attempts).

About 4 of these free throws in each of the 24% of games that get there, and a bit over half of them are in the last 30 seconds. If you are fouling while trailing inside 30 seconds, take 10 points off the shooter's rate. The player-by-player list from the first 665 games (Harden, Gilgeous-Alexander down; George, White steady) was 12 to 22 attempts each and was not rerun.

### 7. Visiting teams miss free throws in Houston **(sweep 5)**

Every visiting free throw, compared with the same shooter's rate in all other buildings (shooters with 30 or more elsewhere, both seasons pooled).

- This season: −4.9 ± 1.5 points (850 attempts), the lowest of the 30 arenas.
- Last season's 153-game sample: −7.0 ± 3.6 (152 attempts). Last season's full team logs, not adjusted for who shot: −3.6 points on 743 attempts (this season the same unadjusted number is −4.8 on 872).
- Same size in quarters 1–3 (−5.2 ± 1.6) and in the 4th (−5.4 ± 2.5), so it is not a late-game crowd effect.
- Houston's own shooters are normal at home: +0.1 ± 1.3 against their rate elsewhere, and in the team logs Houston's home-minus-road free-throw percentage is −0.6 and +0.4 points in the two seasons. It is not the rims.
- In last season's full logs Houston was the second-lowest building of 30 (the Clippers' was lowest at −3.0 and is +2.5 this season).

Visitors take about 21 free throws there, so this is about one point a game in Houston's favour in every home game. Cause unknown. The caveat is that this was the worst of 30 arenas and the worst of 30 is expected to be about −3 by luck alone; what makes it a candidate is that the same building was 3.6 points low over the whole season before. The two seasons were looked at together when Houston was picked out (it is the lowest arena on the two combined, −4.2), so last season is a second sample, not an out-of-sample test. A third season would be one. Arenas in general are not a thing: the spread across buildings is 1.9 points against 1.4 expected from noise, even-odd correlation 0.24, season-to-season 0.19. Oklahoma City (−3.6 ± 1.4) and New York (−3.1 ± 1.5) were low this season and not last season.

---

## Smaller, real, not a priority

**The bonus.** Being in the penalty is worth +0.028 points per possession on the full season (halves +0.038 and +0.018), down from +0.05 on the first 665 games. Last season was +0.05. Free-throw trips go from 11.5% of possessions to 18.0%. Teams spend about 6 minutes a game with the opponent in the penalty (New York 4.6 on offense, Dallas 7.5). Within a team, each extra minute is still +0.16 ± 0.07 net rating. Getting there early is worth maybe half a point a game at the extremes. Washington puts itself in the penalty most on defense (8.0 minutes). Dallas least (4.2).

**Challenges exist and win.** 1,739 coach challenges in 1,228 games, 0.71 per team-game, won 65% of the time, 60% in the 4th quarter. The play-by-play does not say which team challenged (`team_id` is 0 on the replay rows), so per-team use cannot be measured.

**Sitting a starter with two first-quarter fouls buys nothing. (sweep 2)** 1,021 cases, 0.83 a game. Coaches pull him within 90 seconds 68% of the time. Those who sat: fouled out 4.5%, reached five fouls 19.7%, played 27.2 minutes. Those who stayed: 3.6%, 17.9%, 29.1 minutes. The foul-out gap is 0.8 ± 1.3 points and the minutes gap is 2.0 ± 0.5. Last season sample (95 cases): sat 1.7% fouled out, stayed 0%, 27.9 against 31.1 minutes. Sitting costs about 2 starter minutes a game it happens and prevents no measurable foul-outs. Caveat: coaches sit the players they are most worried about, which should make sitting look better, not worse.

**The first possession of a quarter is a bad one. (sweep 2)** On the full season: Q1 1.02, Q2 1.07, Q3 1.06, Q4 1.09, against 1.13 for other dead-ball starts. Last season: Q1 0.99, Q2 0.98, Q3 1.14, Q4 1.04. More turnovers (17.1% against 14.8% on other dead balls). Four of these a game per team, so about 0.3 points of offense a game is left on the table, by both teams. Team samples are still too small to rank anyone.

**Plays drawn up after a timeout do not beat flow offense. (sweep 2)** Possessions after the team's own timeout score 1.08 against 1.13 for other dead-ball starts (6,786 of them; halves 1.10 and 1.07). Last season 1.07. Team after-timeout numbers from the first 665 games sat on about 130 possessions each and were not rankable.

**Discipline points are real but did not track winning. (sweep 2)** Per team-game, teams give away about 2.0 points on things that are not basketball: technical free throws 0.44 a game (82% made), fouls on three-point shooters 0.38, shot-clock violations 0.67, backcourt/8-second/5-second 0.17, defensive three seconds 0.13, flagrants 0.10. Within a team, games with more points given away were games with a better net rating (+0.46 ± 0.21 per point). Something about leading causes these, so the raw count is not a lever as measured. The Detroit 2.8 / Miami 1.2 ranking was the first 665 games and was not rerun.

**Unused timeouts. (sweep 2)** The number in the timeout description counts timeouts used, and includes challenges. In close games (final margin 5 or less) teams finish with 0.82 unused on average; 24% of close team-games and 13% of close losses end with two or more unused. Houston 1.6 a game, Utah 1.4, Portland 1.2; Denver and Sacramento 0.3, Oklahoma City 0.3. An observation. There is no measured cost of the unused timeout.

**A player in foul trouble fouls 60% less and the defense gives up the same. (sweep 5)** "In trouble" is one more foul than the quarter number at the start of the possession (2 in the 1st, 3 in the 2nd, 4 in the 3rd, 5 in the 4th). 5.8% of possessions have such a defender on the floor. Compared with the same player in the same quarter of other games: his fouls drop from 1.75% of defensive possessions to 0.69%; the opponent's points per possession are −0.003 ± 0.011 (halves +0.001 and −0.007); opponents do go to the rim more (+2.2 ± 0.6 points of first shots, both halves) but make 1.6 ± 0.9 points fewer of them, and free-throw trips are +0.4 ± 0.4 points. Last season's sample: points −0.010 ± 0.040, fouls 2.2% to 1.0%, rim share +2.0 ± 1.8. The drop in fouling is about the same for bigs, forwards, and guards. Coaches choose who stays in with fouls, so this describes the players they trusted to stay, not every player. Together with the sweep 2 result (sitting him prevents no foul-outs), the case for leaving him in is now two-sided: he does not foul out more and he does not defend worse. For the offense, attacking him is not worth points. **At the other end (sweep 6):** with a player in foul trouble on the floor his own team's offense scores +0.027 ± 0.011 per possession more than in the same quarter of his other games, but those possessions are in the bonus 19% of the time against 9% (a game where he has fouls is a game with a tight whistle). Inside the same bonus state and part of the quarter it is +0.020 ± 0.011 (halves +0.032 and +0.013), with free-throw trips +0.7 ± 0.3 points. He takes the first shot as often as usual (+0.6 ± 0.4 points) and turnovers do not move (−0.3 ± 0.3). There is no cost at the offensive end either.

**Cold off the bench. (sweep 5)** Each attempt against the shooter's own rate, taking out the kind of attempt (first or second free throw; pull-up, step-back, catch-and-shoot), garbage time, the last two minutes of the 4th for free throws and the last 30 seconds of each quarter for shots.

- Free throws in the first two minutes after checking in: −2.2 ± 0.6 points (6,921 attempts; halves −2.3 and −2.3). After two minutes it is gone (−0.1, −0.4). Players who started the quarter are at +0.6.
- Threes in the first 45 seconds after checking in: −2.6 ± 0.8 (4,272; halves −1.9 and −2.7); first two minutes −1.8 ± 0.5.
- Long twos in the first 45 seconds: −2.1 ± 1.3.
- Last season's sample points the same way and is far too small (free throws −1.7 ± 3.1, threes −0.7 ± 2.1).
- No fatigue the other way: a shooter who has been out seven minutes or more is at −0.3 ± 0.7 on free throws and −0.3 ± 0.7 on threes.

About five threes and three free throws per team-game fall inside those two minutes, so roughly 0.3 points a game. For the defense it is a tiebreaker on whom to foul and whom to leave, not a scheme.

**The first two trips after an offense changes players score less. (sweep 5)** Same ten players on the floor, comparing the first trips of the stretch with the later ones, after taking out how the possession started, timeouts, dead-ball fouls and the time of the quarter. When only the offense substituted: first trip −0.033 ± 0.016, first two trips −0.049 ± 0.014 (halves −0.045 and −0.053). Last season: −0.113 ± 0.045 and −0.069 ± 0.042. When only the defense substituted: −0.002 ± 0.017 and −0.020 ± 0.014 (last season −0.016 and +0.002). So new defenders are ready and new scorers are not, but the clean contrast between the two is only −0.03 ± 0.02 this season. About six such trips per team-game, so 0.2 to 0.3 points a game. It does not matter whether the new group gets the ball first or defends first (−0.031 and −0.038). Not established; listed because both seasons and both halves agree in sign and it matches the cold-shooter result.

**Holding for the last shot of a quarter and shooting in the final second. (sweep 5)** Possessions that start with 13 to 24 seconds left in quarters 1–3 (1,613; 0.66 per team-game). Own points minus what the opponent scores in the rest of the quarter, by when the shot went up: final second 0.79 ± 0.06 (24% of them), 1 to 2.5 seconds 0.92, 2.5 to 4 seconds 0.89, 4 to 6 seconds 1.23 ± 0.11 (9%; halves 1.10 and 1.34), 6 or more 0.82 (the opponent gets 0.89 back). Fouled 1.26. Turned over −0.48. The 4-to-6 window scores 1.39 on 49% shooting and gives up 0.20. Last season's 192 possessions do not line up (final second 1.07, 4 to 6 seconds 1.06). The good shots may simply be the ones that happen to come open earlier, so this is a lean, not a rule: do not treat the buzzer as the target. The habit is only weakly a team trait (even-odd 0.24): Charlotte shoots in the final second 37% of the time, Minnesota, Phoenix and Portland 31%; Dallas 7%, Houston 12%, Oklahoma City 14%.

---

## Known already, confirmed here, should be in the model

**Rest. (sweep 3)** Full-season game logs, within team, controlling for home court. Own back-to-back: −1.7 ± 0.8 points this season, −3.1 ± 0.9 last season. Opponent on a back-to-back: +2.0 ± 0.8 and +2.7 ± 0.9. Each day of rest edge (capped at 3): +0.8 ± 0.4 and +1.3 ± 0.3. Home court is worth 1.7 points this season and 1.9 last season. Raw margins by days of rest this season: one day −1.2, two +0.2, three +0.9. The fatigue shows up as offense (offensive rating −1.5 ± 0.8 on a back-to-back), not as pace (−0.2 ± 0.3), distance run, deflections, contested shots, or rebounding, all of which are flat. Halves disagree on size this season (+0.3 and −3.7), so lean on the two-season picture: about 2 points for a back-to-back.

**Hustle stats, sorted into real and mechanical. (sweep 4)** 766 team-games with hustle boxes, within team, per 100 possessions, effect of one within-team standard deviation on net rating:

- Contested shots: +1.7 ± 0.5 (halves +2.6, +1.0). This one is real defense. Contesting 7 more points of the opponent's shots (share of their attempts contested, league average 45%) lowers their effective field-goal percentage by 1.7 points and defensive rating by 2.4 ± 0.4. That is the clearest effort lever in the tracking data.
- Deflections: +2.1 ± 0.5 (both halves +1.9, +2.3), but it is all turnovers. One standard deviation (5 deflections) is 1.3 points of opponent turnover rate, and after controlling for turnovers the defensive rating effect is +0.1 ± 0.2. A deflection is a turnover that was counted twice, not a hidden lever.
- Defensive box-outs: +1.2 ± 0.5 raw, 0.1 ± 0.2 after controlling for the opponent's shooting, and no effect at all on opponent offensive-rebound rate (0.000 ± 0.001). Box-outs are counted on misses, so more misses means more box-outs. Mechanical.
- Charges drawn: +0.9 ± 0.5 per 0.6 charges. A charge is a turnover. Mechanical.
- Screen assists: offense +1.1 ± 0.4, defense also +1.0 ± 0.4 worse. Net zero.
- Loose balls recovered, passes, touches, offensive box-outs: nothing (all within ±0.7 and halves disagree).

**What a turnover costs, by kind. (sweep 5)** Cost is the 1.36 points a possession is worth when it is not turned over, plus what the opponent's next possession scores above the 1.15 it scores after a normal ending.

| kind | cost, 2025–26 | cost, 2024–25 | per team-game |
|---|---|---|---|
| Lost ball, stolen | 1.55 | 1.55 | 2.6 |
| Bad pass, stolen | 1.54 | 1.54 | 4.2 |
| Lost ball out of bounds | 1.39 | | |
| Offensive foul | 1.38 | 1.32 | |
| Bad pass out of bounds | 1.33 | 1.39 | |
| Travel | 1.31 | | |
| Shot-clock violation | 1.30 | 1.13 | |

A stolen ball costs about 0.2 points more than a dead one, and the cost is the same whether it happens 3 or 20 seconds into the possession. Teams differ by a lot: Boston has 4.9 turnovers stolen a game, Philadelphia 5.9, Oklahoma City 6.0; Portland 9.1, Chicago, Washington and Golden State 7.8. Being stolen from is a stable offensive trait (even-odd 0.72) and so is stealing (0.71), and they add: a careless offense against a stealing defense loses exactly the sum, no more (product term 0.0000 ± 0.0006 per possession).

**What the next possession is worth, by how this one ended. (sweep 5)** Opponent's points on its next possession, this season and last: after a steal 1.34 and 1.34; after a defensive rebound 1.19 and 1.15; after a rebounded missed free throw 1.15 and 1.11; after a dead-ball turnover 1.14 and 1.13; after a made basket 1.13 and 1.11; after made free throws 1.11 and 1.12. A missed shot costs 0.06 on the next trip compared with a make. A miss at the rim costs slightly more than a missed three this season (1.23 against 1.18) and no more last season. A miss that followed an offensive rebound costs no more than any other miss (1.175 against 1.19; 1.13 against 1.15 last season), which is the third separate check that crashing has no transition price.

---

## Dead ends

Checked, and they do not move the score, or the data cannot answer them.

**Who guards whom, beyond shot volume.** See item 5 above. It changes the star's attempts. It does not change the trip.

**Switching, help defense, playoff matchups.** The columns came back empty. `switches_on` is all zeros. There is no playoff matchup table. Synergy defensive rows for cuts, putbacks, transition, and misc came back empty. The win-probability endpoint returns an empty body.

**Defender stint length.** Looked like longer stints were worse defense. It was transition possessions mixed in. At the team level, how stable the assignments are has about no relationship with defensive rating.

**Lineups built around the opponent's stopper.** Reconstructed the floor from starters and substitutions (name matching had to strip accents; team rebounds were being counted as players). A star is worth about the same with the opponent's best defender on or off: +0.068 vs +0.087 points per possession on offense. The difference is inside the noise. Star-plus-defenders versus star-plus-scorers was too noisy to call.

**Pushing after a short miss as a standing rule.** +0.12 this season, +0.02 last season. The layup is good both years. The rest of the push was not, last year.

**"One guard always stays back."** See item 1. The second body being a guard had no measurable cost. The rate regression points the wrong way for guards but does not clear the noise.

**Timeouts to stop a run.** After the opponent outscored them by 8 or more over the previous 6 possessions, a timeout did nothing to the next 6: −0.26 vs +0.13 this season, +0.44 vs −0.08 last season. Both inside the noise. Only 503 such runs this season, 112 last season.

**Slowing down with a 4th-quarter lead.** A first cut said slow leaders bleed 2.3 points more than fast ones. That was the opponent scoring: a made basket forces a slow inbound, so "slow" was just "the other team is making shots." Measured only on the leader's own defensive-rebound starts, pace changes the rest of the lead by 0.01 ± 0.12 points per second, and the win rate is 91% either way.

**Take fouls.** 910 in 1,228 games, 0.74 per game. Of the 198 that line up with a possession, 58% are followed by free throws and that possession is worth 1.18, about what the break was worth anyway. Not enough, outside the penalty, to say whether the foul helped.

**Heaves.** The 2025–26 rule change already fixed the old habit of letting the clock run out. 89% of possessions that start with 1.5 to 5 seconds left in a quarter get a shot. Shots from 40 feet and out go in 2.2% of the time (25 of 1,148). The teams that pass one up most still take about 82% of them. There is not much left to gain.

**Fouling to get into, or stay out of, the bonus as a big edge.** The bonus is real and small. See above. It is not a hidden point a game.

**Early offense after a long rebound, and early floaters.** Ties. Already in item 2.

**The hot hand. (sweep 2, corrected in sweep 6)** A three after two straight made threes goes in 1.9 ± 0.5 points less often than the shooter's rate on his other threes (7,562 threes). After two misses: +0.2 ± 0.4. Last season's sample: +0.5 ± 1.7 after two makes, +0.9 ± 1.0 after two misses. The numbers first written here (−2.3 and +0.7 this season, −2.5 ± 1.5 and +3.2 ± 0.9 last season) compared each shot with the shooter's season rate, which already contains the two makes or two misses that define the streak. That pushes the answer toward "hot shooters miss, cold shooters make", and with few threes per shooter in last season's sample it produced all of that season's effect. The corrected reading: there is no hot hand and no cold hand; this season a shooter coming off two makes is a little worse, and part of that is the shot he takes (see Game theory). Do not feed the hot shooter. Do not pull the cold one.

**Icing the free-throw shooter. (sweep 2)** First free throws preceded by a timeout: −1.6 ± 1.4 points against the shooter's own rate (992 iced), +2.1 ± 3.3 last season. Nothing there.

**Milking the clock with a late lead. (sweep 2)** Last three minutes, up 1 to 5. Possessions that take 18 or more seconds to the first shot score 1.02 against 1.22 for quicker ones, and the team wins 80.5% against 80.0%. Per second slower: +0.002 ± 0.001 win probability, with the two halves on opposite sides of zero. The points lost and the clock gained cancel. For the trailing team, speed does not matter either (0.000 ± 0.001 per second).

**Clutch offense in general. (sweep 2)** Last three minutes within 5: 1.15 points a possession against 1.16 normally (4,121 possessions). Trailing teams shoot sooner (median 12 s against 18 s for leaders) and score more (1.18 against 1.11), which is the leader's clock-milking, not a lesson.

**Bench windows. (sweep 2)** First three minutes of the 2nd and 4th quarters, when starters sit. League offense drops to 1.10 and 1.14 from 1.16. The spread of team net scores in those windows (0.7 to 0.85 points a game across teams) is the same size as sampling noise at 44 games. Nothing can be said about any team yet. Rerun when the season is loaded.

**Who grabs the defensive rebound. (sweep 3)** Guards take 36% of them, forwards 29%, bigs 27%. The push after a guard's rebound is +0.08 ± 0.02 on the full season (halves +0.10 and +0.06) and was −0.02 ± 0.04 last season. Not a rule until it shows up in a second season.

**Pushing after a block. (sweep 3)** 8% of defensive-rebound starts follow a block. They score +0.03 ± 0.02 against other defensive-rebound starts on the full season, and the two halves disagree (+0.08 and −0.01). Last season was 0.00 ± 0.05. Not a separate rule from the short-miss push, which itself did not hold up last season.

**Pushing after a missed free throw. (sweep 3)** Teams push only 17% of these. When they do: −0.09 ± 0.06 this season, −0.04 ± 0.14 last season. The defense is already set. Lean against it; too noisy to call.

**The home whistle. (sweep 3)** Fouls called on the home team 16.7 a game, on the visitors 17.0. Shooting fouls 10.3 against 10.5. Last five minutes of close games 2.13 against 2.19. There is no whistle. The home edge in points is 1.7 ± 0.5 a game this season and 1.9 last season. A late-close home scoring edge of +0.09 ± 0.03 a possession on the first 665 games was −0.08 ± 0.08 last season, so no claim.

**Referees. (sweep 3)** The calling official is named on every foul row, so this can be measured. 80 referees, 73 with 10 or more games. Individual call rates run from 8.8 to 15.4 personal fouls a game and are stable across halves of the schedule (r = 0.61). That is mostly the share of the crew's calls, not the crew's total. The sum of the three officials' leave-one-out averages predicts +0.24 ± 0.13 actual fouls per expected foul (the crews only differ by 1.4 expected fouls), +0.40 ± 0.24 free throws, and +0.09 ± 0.42 points. No official is reliably home-friendly (split-half r = 0.02 on home share). Referee assignment does not move the score.

**Momentum. (sweep 4)** After a team outscores the other by 8 or more over 6 possessions (not late in the 4th, lead 15 or less), its next 6 possessions net +0.07 ± 0.08 on the full season (1,570 runs) and +0.14 ± 0.20 last season. Controlling for the margin, the run itself is +0.07 ± 0.08. Runs do not continue.

**Letdown and bounce-back games. (sweep 4)** Within team, controlling for home court and back-to-backs, in the full-season logs. After a win by 20 or more: +2.7 ± 1.0 this season, −0.1 ± 1.1 last season. After a loss by 20 or more: +1.4 ± 1.0 and −1.8 ± 1.1. Per point of the previous game's margin: 0.005 ± 0.02 and 0.027 ± 0.02. After three straight losses: +0.3 ± 0.9 and −0.7 ± 0.9. The last game tells you nothing about the next one once you know the team.

**Fouling when up three in the last 24 seconds. (sweep 4)** 108 situations in 1,228 games; the leader fouled first in 29 of them. Defended: leader won 97%, the trailer got a three off 71% of the time. Fouled: won 90%, went to overtime 14%. Still too few. Noted so nobody expects an answer from one season.

**Answering a three with a three. (sweep 5)** The possession after the opponent's made three scores −0.002 ± 0.009 against the one after a made two, and teams take fewer quick threes after a three, not more. Last season −0.033 ± 0.025. Nothing to stop and nothing to exploit.

**The foul to give. (sweep 5)** At the end of a quarter the defense has a foul to give on 24% of last possessions and uses it 27% of the time. Used: 0.88 points allowed. Kept: 0.96 (−0.07 ± 0.09; 211 against 570). With none to give: 0.89. Last season +0.02 ± 0.31. Too few to call.

**Arenas, apart from Houston's free throws. (sweep 5)** Visitors' three-point percentage by arena has a spread of 1.5 points against 1.2 from noise, and last season's ranking predicts this season's at 0.20. Lakers (−2.7, −2.0), Clippers (−1.6, −2.9) and Sacramento (+2.5, +2.3) repeat in sign, which is about what chance gives with 30 buildings. League-wide, home teams shoot free throws +0.9 and 0.0 points better than road teams in the two seasons and threes +0.7 and +1.0.

**What a back-to-back does to shooting. (sweep 5)** Two-point percentage −0.5 in both seasons, threes +0.1 and −0.8, points −1.0 and −1.9. The rest penalty is real (see above) and is not one shot type.

**Attacking a defender in foul trouble. (sweep 5)** See the smaller-real section: more rim attempts, same points. A first cut showed +0.045 points and double the free-throw trips; that was the foul committed on the possession itself being counted as "already in trouble". A second cut inside the same game showed the defense getting better (−0.030); that one is regression to the mean, because the stretch before a player gets into trouble is by definition one where fouls were being called.

**Size against size. (sweep 5)** Bigs on the floor for each side, inside each offense and each defense. Playing two bigs against one: +0.011 ± 0.013 points per possession (last season's sample +0.10 ± 0.04, on 2,500 possessions). A defense with two bigs against an offense with one: −0.027 ± 0.012 this season with the halves at −0.006 and −0.035, and 0.00 ± 0.04 last season. A defense with no big: +0.005 ± 0.010. Size moves where the shots come from (two bigs on defense: 2 points fewer at the rim, 2 more threes; no big: the reverse; both halves) and offensive rebounds by under a point. It does not move the score in a way that repeats. Who the bigs are matters more than how many.

**Tired fives. (sweep 5)** Average time the five have been on the floor this quarter. A defense that has been out seven minutes or more allows 0.053 ± 0.022 fewer points, not more, because the fives that stay out are the starters. Offense rises 0.017 a minute for the same reason. Pushing against a long-serving defense gains +0.10 ± 0.08 against +0.08 ± 0.01 otherwise, and offenses push 3.1 ± 0.8 points less often against one, not more. Without a rating for every player this cannot separate tired from good, and individual shooters show no fatigue inside a stint (see cold off the bench).

**"They are bad at X" on defense. (sweep 5)** See the next section. Points allowed in any one situation, beyond the team's overall defense, does not repeat between even and odd games.

**Strength against the matching weakness. (sweep 5)** See the next section. Everything adds; nothing multiplies.

**Third-quarter teams and bench minutes. (sweep 5)** Team net points per trip in each quarter, minus the team's overall number, even games against odd games: 1st −0.18, 2nd −0.14, 3rd +0.18, 4th −0.06. First three minutes of the 2nd and 4th (benches) −0.11. First three minutes of the 1st and 3rd (starters) +0.04. Last three minutes of quarters −0.09. On the full season there is still no part of the game that a team is reliably better or worse in than it is overall.

---

## Opponent-specific and on-floor edges **(sweep 5)**

The question was what one team can exploit in a particular opponent. `results/exploit/team_weaknesses.csv` has every team, on offense and on defense, in 22 situations; `team_opportunities.csv` has what each team leaves on the table.

### What repeats about a defense is what it allows, not how well it defends it

For each situation: the spread across the 30 teams, whether a team's even-game number matches its odd-game number, and how much of a team's gap from the league shows up in a game that was left out ("carry-over"; 1.0 means all of it).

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

So "they are bad in transition" or "they cannot guard the rim", read off points allowed, is the team's overall defense plus noise. Scout the first table. This season's ends of each:

- Rim attempts allowed: Boston 27%, Sacramento 31%, Houston 32%; Brooklyn and Chicago 39%, New Orleans and Washington 38%.
- Threes allowed: Minnesota 37.5%, Indiana 38%, Orlando 39%; Utah, Boston, New Orleans, New York 46%.
- Corner threes allowed: Minnesota 8.7%, Houston 9.1%; Oklahoma City 14.1%, New York 13.4%, Utah 13.1%, Denver 12.8%.
- Turnovers forced: Oklahoma City 17.0%, Detroit 16.9%, Phoenix 16.6%; Denver 11.7%, Chicago 12.4%, Indiana 12.8%.
- Free-throw trips given: Washington 14.1%, Utah 13.6%, Detroit and Indiana 13.4%; San Antonio 10.6%, Charlotte 10.9%.
- Offensive rebounds given after a miss: Washington and Memphis 32%, Philadelphia 32%, New Orleans 31%; Denver 26%, San Antonio, Charlotte, Boston 27%.
- Lets you run after its miss: Utah 56%, New Orleans 56%, Philadelphia 55%; Toronto 47%, San Antonio 48%, Boston and Oklahoma City 49%. Teams that let you run more also give up more on those trips (0.44 across teams).

On offense the picture is different: how a team scores on a kind of shot is its own trait beyond its overall offense (threes even-odd 0.54, carry-over 0.43 ± 0.17; twos outside 4 feet 0.51 and 0.45 ± 0.15; rim 0.40 and 0.65 ± 0.12; late clock 0.31 and 0.43 ± 0.16). An offense's first trip of a quarter is weakly its own trait too (even-odd 0.35 beyond overall, carry-over 0.15 ± 0.17), on 2.2 trips a game. The "beyond overall" carry-over for offense after a made basket and in the half court comes out negative (−0.8 ± 0.3, −0.7 ± 0.3); those two situations are half of all trips, so subtracting the overall number from them is close to subtracting them from themselves, and the figure means nothing. And what an offense chooses to do is the most stable thing in the table: three-point share 0.94, rim share 0.89, running after a rebound 0.89, offensive rebounding 0.86.

### Nothing pays extra against a team that is weak at it

Each of these asks whether a strength meeting the matching weakness gives more than the two added together.

- Pushing against a weak transition defense: the push gain is +0.080 ± 0.009 and rises by +0.013 ± 0.008 for each standard deviation of weaker transition defense (halves +0.012 and +0.013; last season −0.017 ± 0.023). Not there.
- Offensive rebounding against a weak defensive glass: one standard deviation of offense is +2.8 points of rebound rate, one of defense is +1.2, and the product adds +0.37 ± 0.16. Real and tiny. A crashing team gets its usual gain plus the opponent's usual leak.
- Stealing against a careless offense: product 0.00 ± 0.06 points of steal rate.
- Rim-attacking offense against a rim-allowing defense: rim share product +0.3 ± 0.2, points −0.003 ± 0.003. Three-point offense against a three-allowing defense: −0.07 ± 0.13 and 0.000 ± 0.003.
- Game level, 1,225 games, margin per 100 beyond the two teams' season strength and home court (1.7 ± 0.4): glass against glass +0.2 ± 0.3; three-point volume against threes allowed +0.1 ± 0.3; free-throw rate against a fouling defense 0.0 ± 0.3; early offense against early offense allowed +0.1 ± 0.3; pace gap −0.2 ± 0.3. A turnover-prone offense against a turnover-forcing defense is −0.9 ± 0.5 (halves −1.2 and −0.7), the only one near the line, and with seven tried one near the line is expected. Checked possession by possession, it is not there: the product is +0.06 ± 0.08 points of turnover rate and −0.002 ± 0.003 points per possession (last season's sample −0.01 ± 0.27 and +0.005 ± 0.007).

The use of this: a game plan does not need to be rebuilt for the opponent. The levers in the Promising section are worth the same against everyone, and the opponent's stable leaks (first table) simply add.

### What each team leaves on the table

`results/exploit/team_opportunities.csv`. Three decisions that are free to change, priced with the full-season effects (two-for-one +0.25, steal push +0.21, pushing after a make −0.12), each measured against the five best teams at it:

- Most to gain: Chicago 0.43 points a game, Atlanta 0.41, Miami 0.35, Charlotte 0.33, Portland 0.32. Least: Utah 0.07, Brooklyn 0.09, Detroit 0.12.
- Most of it is pushing after the opponent scores. Chicago and Atlanta do it after 12.3% of makes, Miami 10.4%; the Clippers 4.3%, Brooklyn 4.4%, Houston and Denver 4.7%. League 7.1%.
- Two-for-one: Oklahoma City takes 50%; Charlotte 12%, Milwaukee 14%, Indiana 16%, Denver 17%, Lakers 19%. A team that always took it would gain about 0.2 a game (Denver 0.28). The habit is only partly a team trait (even-odd 0.37).
- Steal push rates are bunched (68% to 81%), so there is little left there.

These sit on top of the bigger items priced earlier: bodies on the glass (about 2 points a game per standard deviation), the reset after an offensive rebound, the missed-free-throw crash, and turnovers that get stolen (1.55 each; 4.9 to 9.1 a game).

---

## Game theory **(sweep 6)**

The earlier sweeps asked what a team gains from doing something. This one asks what happens when the other side answers, and what a decision is worth in wins instead of points. `code/gametheory.py`; numbers in `results/gametheory/summary.json`. This season's full play-by-play unless noted.

### Each finding as a game

| finding | who chooses | can the other side answer? | what the data says |
|---|---|---|---|
| Crash the glass | Offense: bodies to the miss. Defense: bodies home, or leak out and run. | Yes | The answer does not pay. Crashing is best whatever the defense does, and staying home is best whatever the offense does. |
| Two-for-one, no reset after your own rebound, shot timing | Offense against the clock | No | Not games. One team's decision. Take the first good shot. |
| Tougher defender on a star | Defense assigns. Star and teammates split the shots. | Yes | Already answered. Shots move until a shot by the star is worth what it always is. |
| Fouling when behind | Trailing team: when and whom | Leader picks who holds the ball | Teams foul at about the right time. Whom they foul is worth more than when. |
| Fouling when up three | Leader | Trailer picks the shot | Defending is at least as good. |
| Player in foul trouble | Coach: sit or play. Opponent: attack him or not. | Yes | Leaving him in costs nothing at either end. Attacking him gains nothing. |
| Hot shooter | Shooter picks the shot. Defense picks the coverage. | Yes | His next three is farther out and more often off the dribble, and goes in a little less. |
| Play after a timeout | Both benches set up | Yes | The defense sets up too. Nets to less than flow offense. |
| "They are bad at X" | Game plan | — | Nothing multiplies (sweep 5), so a team's best plan does not depend on the opponent's weakness. Scout what they allow, not what they are bad at. |
| Houston free throws, cold shooters, late free throws | Nobody chooses these | Only through whom to foul | Inputs to the fouling decision. |

### The crash against the leak-out

The standard objection to crashing is that the defense will leak out and run. On 2,444 team-games, with the offense's team and the defense's team both held fixed, per one standard deviation inside a team (offense 0.124 bodies per miss around 0.41; defense 0.219 around 0.96):

| | offensive rebound rate | offense's net rating per 100 |
|---|---|---|
| Offense sends more bodies | +5.3 points | +2.41 ± 0.38 (halves +1.70, +3.25) |
| Defense keeps more bodies home | −4.5 points | −0.74 ± 0.29 (halves −0.59, −1.03) |
| Both at once, beyond the sum | +0.2 ± 0.1 | −0.54 ± 0.31 |

- What the defense scores after its own rebound does not move with how hard the offense crashed (+0.006 ± 0.007 points per possession) or with how many of its own bodies stayed home (−0.001 ± 0.006).
- When the defense runs more after its rebounds (first action inside 8 seconds; 51% now), the crashing team's net rating is +0.91 ± 0.30 per standard deviation. Running is worse for the team that runs, both halves (+0.93, +0.97).
- The two sides' body counts move together in the same game (correlation 0.55). Part of that is mechanical: both count players near the same ball. It is why the two are estimated together.

The two-by-two game, each side one standard deviation up or down, payoff is the offense's net rating per 100:

| | defense stays home | defense leaks out |
|---|---|---|
| Offense crashes | +1.1 | +3.7 |
| Offense holds back | −2.6 | −2.2 |

Crashing is better in both columns (+3.7 and +5.9). Staying home is better for the defense in both rows (leaking costs it 2.6 if the offense crashes and 0.4 if it does not). So the game has one answer and no mixing: crash, and stay home. The same table in points per miss (second-chance points minus what the defense scores off its rebound) gives the same answer.

Break-even for the counter: one standard deviation more crashing is +2.4 per 100. The defense starts 27.1 possessions per 100 from its own rebound, so it would need 0.089 more on every one of them to cancel it. Pushing one now gains 0.055, and pushing every one of them instead of half would add 0.72 per 100. The counter cannot pay for the crash.

What this leaves open: theory says every offense should already be crashing, and they are not. Either coaches are pricing a transition cost that is not there, or there is a cost outside these columns (fouls, legs over a season). The estimates come from game-to-game differences inside a team, which a coach did not assign at random.

### Shot timing as a stopping problem

The rule: shoot when the shot in front of you is worth more than the rest of the possession. 101,614 half-court possessions after a made basket, made free throw or dead-ball turnover, no timeout, 1.131 points overall.

| seconds into the possession | share that shoot here | a shot here scores | waiting scores | a long two here | a three here |
|---|---|---|---|---|---|
| 6–9 | 5% | 1.42 | 1.12 | 1.27 | 1.32 |
| 9–12 | 14% | 1.35 | 1.10 | 1.17 | 1.25 |
| 12–15 | 25% | 1.33 | 1.07 | 1.12 | 1.31 |
| 15–18 | 34% | 1.29 | 1.04 | 1.11 | 1.27 |
| 18–21 | 41% | 1.29 | 0.99 | 1.09 | 1.31 |
| 21 or more | 86% | 1.21 | 0.37 | 1.01 | 1.25 |

- "Waiting" is everything that happens if the ball is not shot in that window, turnovers included. It falls about 0.01 points for every second from 6 to 21.
- The three is worth 0.15 to 0.31 more than waiting at every point up to 21 seconds (and far more after that), both halves, and 0.10 to 0.33 in last season's sample from 6 seconds on. It never gets better by waiting: 1.25 to 1.32 throughout.
- The weakest shot teams take, the two from outside 4 feet, is 0.05 to 0.10 above waiting from 12 seconds on (both halves; last season +0.06 to +0.07). Turnovers in the window are counted against waiting, and some of them come from trying to get a shot; that is worth about 0.04, so the long two is roughly level with waiting. That is what a team stopping at the right time looks like: the worst shot it takes is worth about what waiting is worth.
- So the average team is not badly mistimed at the margin. What the table adds is the price: a second of half-court clock costs about 0.01 points, and a three of the kind teams already take is never worth passing up to run more offense. That is the same result as the reset after an offensive rebound (item 3), the two-for-one (item 4) and the end-of-quarter hold.
- These are the shots that were taken. A shot that was passed up may have been worse than the ones in the table.

### A win-probability model for the fourth quarter

The league's win-probability endpoint is empty, so this is fitted here: the chance that the team with the ball wins, from the score margin and the seconds left, on 39,952 possession starts in the 4th and overtime with the margin inside 15. Across margin-by-time cells it is off by 1.8 points on average. It is weakest where it is needed: at 15 to 30 seconds it gives the team trailing by 1 to 3 a 26% chance against 20% actual, and the team leading by 1 to 3 86% against 93%. Late-game numbers below are good to a few points of win probability, not better.

One point a game is worth 2.2 wins over 82 games (30 teams this season, correlation 0.97).

### Behind late: when to foul, and whom

What teams do now, share of the leader's possessions fouled inside 6 seconds:

| seconds left | lead of 1–3 | lead of 4–6 |
|---|---|---|
| 0–10 | 87% | 76% |
| 10–20 | 70% | 67% |
| 20–30 | 36% | 56% |
| 30–45 | 8% | 28% |
| 45–60 | 2% | 9% |

The model compares fouling at once with defending the possession (the leader's unfouled possessions run 18.4 seconds and score 1.10). Seconds left at which fouling becomes the better choice, for a 78% shooter: down 1, 24; down 2, 26; down 3, 30; down 4, 37; down 5, 44; down 6, 53. Against a 68% shooter: 26, 32, 42, 54, 68, 75.

- Down 1 to 3, teams switch to fouling between 30 and 20 seconds. So does the model. No edge.
- Down 4 to 6 the model would foul 10 to 20 seconds sooner than teams do. The gain is under half a point of win probability, and the model flatters the trailing team in exactly this range. Not established.
- The plain comparison cannot settle it: with the lead and the seconds left held fixed, trailing teams that fouled early won 0.9 ± 1.8 points less often (548 possessions, 216 fouled).
- Whom to foul is worth more than when. Ten points of free-throw percentage on the shooter is worth 2.5 to 2.9 points of win probability to the fouling team when down 1, 1.4 to 1.7 down 2, 0.6 to 1.0 down 3. Inside 30 seconds every shooter is about 10 points worse than his season number (item 6), so the season percentage understates fouling by that much, and a shooter who has just checked in is another 2 points worse (cold off the bench).
- For the leader, the same numbers run the other way: the ball should be in the hands of the best free-throw shooter, and his season percentage overstates what he will make.

### Up three: foul or defend

Teams down three in the last 24 seconds make 17.6% of their threes (102 attempts). On 160 such possessions the trailing team took a three first 47% of the time, went to the line first 29%, and won 8.1%.

| seconds left | leader's win chance if it defends | if it fouls a 78% shooter | if it fouls a 68% shooter |
|---|---|---|---|
| 20 | 0.865 | 0.824 | 0.841 |
| 10 | 0.899 | 0.871 | 0.886 |
| 5 | 0.925 | 0.911 | 0.923 |

Defending is at least as good at every point, because the three goes in so rarely. The raw count from sweep 4 agrees in direction (defended, won 97%; fouled, won 90%; 108 cases). The levels in the table are too low for the leader (see the model's limits above); the comparison between columns is the result. Fouling only catches up under 5 seconds against a poor shooter.

### The star and his defender, as an equilibrium

If the offense is choosing well, it should move shots away from a star who is guarded well until a shot by him is worth what a shot by someone else is worth. Then his volume falls and his efficiency does not. That is what item 5 shows: against a defender one standard deviation tougher, a star's attempts fall 0.021 per possession, his points per shot move +0.005 ± 0.020, and his teammates pick up +0.023 of the 0.029 he loses. Medium scorers do the same and their points per shot go up (+0.044 ± 0.016), which is what dropping your worst shots does.

Two things follow for the defense. A stopper's value does not show in the star's percentage, so that is the wrong place to look for it. And the assignment matters more than the stopper: the same defender on a role player gives the offense +0.023 ± 0.009 a trip, and a star who gets a defender usually used on lower scorers is worth +0.037 ± 0.008 a trip to his team, with the caveat in item 5 that those trips may already have been won before the matchup was recorded.

### Foul trouble, both ends

The coach's choice is to sit him or play him. Sitting costs about 2 starter minutes (sweep 2) and prevents no measurable foul-outs. Playing him: he fouls 60% less, the defense gives up the same (−0.003 ± 0.011), and the offense with him on the floor is not worse (+0.020 ± 0.011 with the whistle held fixed). The opponent's choice is to attack him or not: they do go at the rim more (+2.2 points of first shots) and gain nothing. Playing him is better whatever the opponent does.

### The hot shooter

After two made threes, the next one is 0.82 ± 0.10 feet farther out than the shooter's average and off the dribble 3.3 ± 0.5 points more often (last season: 0.87 feet, 3.2 points). When it comes inside a minute it is 1.04 feet farther and off the dribble 5.8 points more often. After two misses it is 0.29 feet closer and off the dribble 2.1 points less often. The make rate after two makes is −1.9 ± 0.5 against his other threes; with distance and shot type held fixed it is −1.8 ± 0.6. So the harder shot is real but explains about a tenth of the drop. Whatever the rest is (tighter coverage is the obvious guess and is not in the play-by-play), there is nothing for either side to gain from the streak. Last season's sample shows the same shot selection and no drop (+0.5 ± 1.7).

### What the per-game findings are worth in wins

At 2.2 wins per point a game over a season:

| finding | points a game | wins over 82 |
|---|---|---|
| One standard deviation more crashing | about 2.4 | about 5 |
| Houston's visitors at the line (home games only) | about 1 in 41 games | about 1 |
| Crashing your own missed free throws, 8% to 26% | 0.45 | about 1 |
| Two-for-one, never to always | 0.25 | about 0.5 |
| Shooters cold off the bench | 0.3 | about 0.7 |
| First possession of a quarter | 0.3 | about 0.7 |
| No reset after your own rebound | 0.1 to 0.3 | 0.2 to 0.7 |
| Stop pushing after the opponent scores | 0.4 | about 0.9 |
| Getting the opponent into the penalty early, at the extremes | up to 0.5 | up to about 1 |
| First two trips after an offensive substitution (not established) | 0.2 to 0.3 | 0.4 to 0.7 |
| The three free decisions together, by team (two-for-one, steal push, no push after a make; `team_opportunities.csv`) | 0.07 to 0.43 | 0.15 to 0.9 |
| One fewer stolen turnover a game (known, not a free choice) | 1.55 | about 3.4 |
| A back-to-back (the schedule, not a choice) | about 2 in those games | — |

Not priced, because no points-a-game figure was established: shooting before the final second at the end of a quarter (a lean, not confirmed last season), contesting more shots, challenges, unused timeouts, discipline points. The rows overlap (the missed-free-throw crash is the same trait as the general crash; the team row contains the two-for-one and the push after a make), so they do not add up to one total.

The late-game items do not convert this way. They come up in about a quarter of games and are priced directly above: up to about 3 points of win probability, when down 1, each time the right player is fouled instead of one 10 points better.

---

## Empty or unusable

Recorded so nobody re-pulls them expecting an answer.

- Win probability (the league endpoint; a fitted one is in `gametheory.py`, sweep 6)
- Switches on the matchup box
- Help defense
- Playoff player-versus-defender matchups
- Synergy defense for cuts, putbacks, transition, misc
- All-Star game logs
- Which team issued a coach challenge
- 5-man lineup tables are the API's top 2,000 lineups, not every lineup
- There is no team usage endpoint
- Play-by-play covers 1,228 of 1,230 games. League tables are the full season.
- "Possessions after the opponent's timeout" are fragments. They show 28% free-throw trips and 27% turnovers because the timeout splits a possession in two (called before free throws, or on a dead ball mid-possession). Do not use `o_ppp_after_opp_timeout` or the "opp" row in `set_plays`. (sweep 2)
- Free-throw rows have an empty `shot_result`; a miss is a description starting with "MISS". (sweep 3)
- The number in a timeout description, "(Full 4 Short 0)" or "(Reg.4 Short 0)", counts timeouts used so far, including challenges, not timeouts left. (sweep 2)
- Hustle boxes exist for 766 team-games only; the backfilled games (marked `partial`) have no hustle, defensive, or matchup boxes, so the hustle section was not rerun. `speed` is empty and `distance` is in mixed units in `team_games.csv`. `tov_pct` and `opp_tov_pct` are the same column there. (sweep 4)
- Foul rows name the calling official at the end of the description, e.g. "(J.Goble)". (sweep 3)
- Fouls "so far" must be counted at the start of the possession. Counted at the first shot or free throw, the foul that caused the free throws is already in the total and every foul-trouble effect is manufactured. (sweep 5)
- A defender who fouls before the first shot and is pulled is not in the five on the floor at the first action, so his foul drops out of any per-player rate unless he is added back. (sweep 5)
- In the 2024–25 possession table `timeout_before_by` is an empty string, not missing, when there was no timeout. `xbase.possessions` fixes it. (sweep 5)
- The first free throw of a pair goes in less often than the second, so any "first attempt after X" comparison on free throws has to be made inside first-of-two and second-of-two. (sweep 5)
- The floor is rebuilt for 93% of play-by-play rows this season and 88% of last season's sample (`results/exploit/events_*.pkl`); the rest have a substitution the name matching could not place. (sweep 5)
- At the buzzer a missed shot is followed by a team rebound credited to the offense, which makes shots in the final second look like they are rebounded 62% of the time. (sweep 5)
- A shooter's "own rate" must leave out the shot being judged and the shots that define the streak. Otherwise two known makes sit in the baseline and every hot shooter looks cold. The bias is about 2(1 − p)/n: half a point at 250 threes, 2.6 points at 50. (sweep 6)
- In `results/patterns/matchup_pairs.csv` the columns `off_team` and `def_team` are team points per possession, not teams. The defender's club comes from `league.rosters`. `def_ppp` is what the defender allows to whoever he guards, so it is low for a defender who is put on non-scorers. (sweep 6)
- A player's foul count goes up in games with a tight whistle, so possessions with him in foul trouble are in the bonus twice as often. Hold the bonus fixed. (sweep 6)
- The fitted win probability overstates the trailing team at 15 to 60 seconds left by up to 7 points. (sweep 6)

---

## What to feed a model, in order

1. Offensive-rebound chances per miss, split by the crasher's position, and the miss being a two or a three.
2. How the possession started (steal, made shot, long miss, short miss) and whether the first action came within 8 seconds, plus the shot zone if it did.
3. What happened in the first 8 seconds after an offensive rebound: putback, kick-out three, floater, or reset.
4. Whether the possession started with 28 to 36 seconds left in the quarter, and whether they went quick.
5. Both teams' rest: back-to-back flags and the rest-day edge. About 2 points a game for a back-to-back.
6. Free-throw percentage in the last 30 seconds of a close game: take 10 points off the shooter's rate. The prior 90 seconds of the two-minute window are normal.
7. Share of opponent shots contested (the one hustle number that is real defense rather than a recount of turnovers or misses).
8. Offensive-rebound rate on the team's own missed free throws (stable team trait, same family as item 1).
9. Minutes the opponent has spent in the penalty.
10. A flag for the first possession of a quarter (scores about 0.1 less).
11. Turnovers split into stolen and dead-ball (1.55 against about 1.35), for both teams. (sweep 5)
12. A flag for the visiting team in Houston: 5 points off free-throw percentage. (sweep 5)
13. Seconds since the shooter checked in: about 2 points off free throws and threes inside the first two minutes. (sweep 5)
14. For the opponent's defense, what it allows (rim share, three share, corner-three share, turnovers forced, free-throw trips, offensive rebounds, early offense after its misses), added to the team's own tendencies. No interaction terms. (sweep 5)
15. For decisions in the last minute, score them in win probability, not points: margin and seconds left, with the shooter's free-throw rate cut by 10 points inside 30 seconds. (sweep 6)
16. For the star's matchup, feed the defender in two parts: how far he holds scorers below their own rate (moves the star's shots, not the trip) and whether he is usually put on lower scorers (the trip is worth about 0.04 more). (sweep 6)

Do not feed matchup identity, lineup composition, timeout calls, 4th-quarter pace, the hot hand, who grabbed the defensive rebound, whether the rebound followed a block, the referee crew, home/away foul differences, scoring runs, the previous game's result, deflections or box-outs on top of turnovers and misses. Those were checked and did not move the score on their own. From sweep 5, also leave out: a defense's points allowed by situation (after steals, in transition, at the rim) once its overall rating is in, the number of bigs on the floor, how long a five has been out, whether a defender is in foul trouble, quarter-by-quarter team splits, the arena (other than Houston's free throws), and whether the last basket was a three. From sweep 6: do not add a crash-by-leak-out interaction (−0.54 ± 0.31, and the main effects carry it), and do not treat the defense's pace after its own rebound as an answer to crashing.
