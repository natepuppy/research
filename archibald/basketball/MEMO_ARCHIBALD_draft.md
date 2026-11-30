DRAFT. Nathan to put in his own words before sending. Every number is in `FINDINGS.md`.

---

Professor Archibald,

Here is where the NBA work stands. Everything is from the 2025–26 season (1,228 games of play-by-play, about 247,000 possessions), checked against a 153-game sample of 2024–25. The rest of 2024–25 is downloading now.

**What held up**

1. Crashing the offensive glass. Within a team, a normal game-to-game swing in bodies near the miss is about 2.4 points per 100 possessions, and it does not come back the other way as fast-break points. About 5 wins over a season.
2. Pushing after a steal is worth +0.21 points a possession. Pushing after the other team scores is worth −0.12.
3. After an offensive rebound, resetting the offense is the worst choice. A kick-out three beats it by about 0.2.
4. The two-for-one at the end of a quarter is worth +0.25 points each time, and teams take it 27% of the time.
5. A tougher defender takes a star's shots, not his team's points. His teammates make up about four fifths of what he loses.
6. Free throws in the last 30 seconds of a close game go in about 10 points less often than the same shooters' normal rate.
7. Visiting teams shoot about 5 points worse at the line in Houston this season and about 4 worse last season. Cause unknown.

Smaller ones: shooters are about 2 points worse on free throws and threes in their first two minutes off the bench; a player in foul trouble fouls 60% less and his team defends the same; the first possession of a quarter is a poor one.

**What the game theory adds**

I asked of each finding what happens when the other side answers.

- Crash against leak-out. I set it up as a two-by-two game: the offense crashes or holds back, the defense keeps bodies home or leaks out. Crashing is better whatever the defense does, and staying home is better whatever the offense does. The leak-out would have to gain 0.09 points on every defensive rebound to cancel the crash, and pushing them gains 0.055 on the ones pushed now. So it is a dominant strategy that teams are not playing.
- Star against defender. This one looks like an equilibrium that is already being played: the star's shots move to teammates until his shot is worth what it always is. His efficiency does not change (+0.005 ± 0.020 points per shot).
- Shot timing as a stopping problem. A three is worth 0.15 to 0.31 more than the rest of the possession at every point on the shot clock. The worst shot teams take, the long two, is about level with waiting, which is what the theory says the marginal shot should be.
- End of game. I fitted a win-probability model for the fourth quarter. Teams trailing by 1 to 3 start fouling at about the time the model says they should. Whom they foul matters more than when: 10 points of free-throw percentage is worth up to 3 points of win probability, and the late free-throw drop in item 6 means the season percentage is the wrong number to use. Up three, defending is at least as good as fouling.
- No interaction terms survived anywhere. A team's strength does not pay extra against the matching weakness. In game-theory terms the best plan does not depend on the opponent.

**What did not hold up**

Most of what we tried. The hot hand, icing the shooter, plays after a timeout, referee crews, momentum, letdown games, attacking a defender in foul trouble, lineup size, tired lineups, and "this team is bad at defending X". All are listed with their numbers so nobody repeats them. I also corrected two of my own earlier numbers during this pass: the hot-hand estimate had a biased baseline, and the star result needed a fairer measure of a tough defender. Both are fixed and noted.

**What I am unsure of**

- Everything was found on one season. I have written down, before looking, what each finding predicts for the unseen 2024–25 games and for 2026–27, and what counts as holding up (`PREREGISTRATION_2026-27.md`).
- The crash result comes from game-to-game differences inside a team, not from anything a coach assigned. If crashing is this good, the question is why teams do not do more of it.
- The win-probability model is off by a few points in the last minute, so the fouling thresholds are rough.

**What I need from you**

1. What are we aiming at: a paper, something a team could use, or inputs to a prediction model? The next steps differ.
2. Which game is worth writing down formally first? My vote is crash against leak-out, because it has the largest effect and the clearest answer. The end-of-game fouling problem is the cleaner piece of theory.
3. Should we wait for the 2026–27 test before showing this to anyone, or write it up with the 2024–25 check and say so?
4. The public data cannot see a shot that was passed up or a defender who leaked out before the rebound. Is tracking data something BYU could get access to?

Nathan
