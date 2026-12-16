# Academic literature (2012–2026) on the NBA "crash the glass vs get back" trade-off: novelty check

Scope note: about 25 search/fetch calls. I read the full text of Wiens et al. (2013), Maheswaran et al. (2012) and Maheswaran et al. (2014). I took the key passages of Skinner (2015/2017) and the "Five Back" repository README from the documents themselves. Everything else comes from abstracts or search snippets, and is flagged as such. Google Scholar "cited by" could not be queried directly; the Semantic Scholar API was rate-limited (HTTP 429); an OpenAlex keyword search returned no relevant tracking-data paper. So the "no later paper" conclusions are strong but not exhaustive.

## Q1. What exactly did Wiens, Balakrishnan, Brooks & Guttag (SSAC 2013) do?

### Takeaway
This is the only academic paper found that directly quantifies the crash-vs-transition trade-off. It uses one season (2011-12) of SportVU tracking data for a subset of 233 games. It measures crashing with team-level counts of players near or moving toward the basket, and it reports descriptive associations only. It has no position split, no out-of-sample test, no causal design and no game theory, and the authors explicitly flag the endogeneity problem.

### Cited Findings
- Citation: Jenna Wiens, Guha Balakrishnan, Joel Brooks, John Guttag (MIT), "To Crash or Not To Crash: A quantitative look at the relationship between offensive rebounding and transition defense in the NBA," MIT Sloan Sports Analytics Conference, 2013 Research Paper Competition. Grantland and some secondary sources date it 2012 (it was covered in early 2013); the PDF is stamped "2013 Research Paper Competition." — [SSAC page](https://www.sloansportsconference.com/research-papers/to-crash-or-not-to-crash); [PDF (SSAC CDN)](https://cdn.prod.website-files.com/68d6be744d7efccc2207f571/68d6be744d7efccc220807a3_SSAC13%20-%20To%20Crash%20or%20Not%20To%20Crash.pdf); [author copy](https://public.websites.umich.edu/~wiensj/papers/SSAC2013.pdf)
- Data: STATS SportVU, 233 games from the 2011-12 season including playoffs. Player {x,y} and ball {x,y,z} positions at 25 Hz. Not all arenas had cameras, so some teams have little data, and teams with fewer than 150 missed jumpers are dropped from team plots. Per-team counts run from 151 to 622 possessions. — [PDF](https://public.websites.umich.edu/~wiensj/papers/SSAC2013.pdf)
- Sample for the crash analysis: only missed field goals from at least 15 ft, giving 6,521 missed jump shots. Mean "reaction time" from release to rebound was 2.22 s (SD 0.65). — [PDF](https://public.websites.umich.edu/~wiensj/papers/SSAC2013.pdf)
- Crash measure, all team-level counts of offensive players:
  - PI: players within 8 ft of the basket at release.
  - PO: players more than 33 ft away.
  - NPC: "neutral" players (8–33 ft) who move at least 5 ft toward the basket.
  - NPR: neutral players who move at least 5 ft away.
  - Crash Index CI = PI + NPC; Retreat Index RI = PO + NPR.
  - Team "strategy" is summarized as the fraction of possessions with CI > RI.
  - — [PDF](https://public.websites.umich.edu/~wiensj/papers/SSAC2013.pdf)
- Outcome on the rebound side: OREB probability rises with CI and falls with RI. A cross-tab of OREB rate runs from 0.40 at (CI=3, RI=0) to 0.04 at (CI=0, RI=4). Overall RI > CI on 42% of misses and CI > RI on 32%. — [PDF](https://public.websites.umich.edu/~wiensj/papers/SSAC2013.pdf)
- The authors state the endogeneity concern themselves: the figure "shows an association… It does not show that crashing the boards causes offensive rebounds. It is possible that more players crash when it appears that getting an offensive rebound is there for the taking." They do not address it further. — [PDF](https://public.websites.umich.edu/~wiensj/papers/SSAC2013.pdf)
- Transition side:
  - High-RI vs low-RI possessions (top vs bottom quartile) are compared on the opponent's next possession via odds ratios by possession length. The retreat benefit is "transient": it is largest for 0–2 s possessions and fades with length.
  - They also define MDET (maximum distance to early threats in the first 5 s, with each player's threat range set at the 75th percentile of his shot distance) on 10,915 continuous possessions under 15 s.
  - MDET rising from 6 to 12 ft goes with about 0.06 more points allowed per possession. A KS test gives p < 0.01.
  - MDET rises with RI and falls with CI (Figure 11). The authors read this as "in agreement with our hypothesis that there is a tradeoff."
  - — [PDF](https://public.websites.umich.edu/~wiensj/papers/SSAC2013.pdf)
- Net-value calculation:
  - Net Gain = P(OREB)·Pts For − P(DREB)·Pts Against, tabulated by CI × RI. The average missed shot is worth −0.549 points.
  - Swapping one player from (CI=1, RI=2) to (CI=2, RI=1) moves net gain from −0.62 to −0.45, or +0.17 points per miss. At about 25 missed jumpers per game, that is "a possible gain of 4 points per game."
  - Washington and Houston were judged near-optimal; Toronto and Golden State could improve.
  - — [PDF](https://public.websites.umich.edu/~wiensj/papers/SSAC2013.pdf)
- Personnel and positions: the paper explicitly does not account for personnel: "this analysis does not account for the personnel on a team… This is an opportunity for further analysis." Its stated limitations include "the positioning of the defensive players, the game situation and especially the personnel on the floor." The only player-specific element is the shot-distance-based threat range used inside MDET. — [PDF](https://public.websites.umich.edu/~wiensj/papers/SSAC2013.pdf)
- Statistical method: descriptive cross-tabs, team scatterplots, quartile odds ratios and a KS test. There are no regression controls (score, time, shot type beyond the 15-ft filter, lineup), no confidence intervals on the net-gain table, and no held-out data. — [PDF](https://public.websites.umich.edu/~wiensj/papers/SSAC2013.pdf)
- Follow-up: Grantland (Zach Lowe) reported that the authors "have since looked at data from the 2012-13 season and found the same effect." That is an informal replication, not published, with no held-out test protocol. — [Grantland](https://grantland.com/the-triangle/party-crashers-debunking-the-myths-of-offensive-rebounding-and-transition-defense/)
- Later academic citation: Skinner & Goldman's survey "Optimal Strategy in Basketball" (arXiv 1512.05652, Handbook chapter) summarizes Wiens et al. as reaching "the tentative conclusion that 'risky' offensive rebounding is usually more valuable than the more conservative strategy of hedging against fast breaks." It frames this as a risk/reward problem but does no new analysis. — [arXiv 1512.05652](https://arxiv.org/pdf/1512.05652)

### Inferences
- Relative to the five claims:
  - (1) Not preregistered and not out-of-sample. Only an informal, unpublished 2012-13 re-check exists.
  - (2) Pre-2018 data, before the 14-second reset rule, the 3-point boom, and full-league tracking.
  - (5) No position or personnel split; it explicitly leaves this to future work.
  - (7) Names the endogeneity concern (the ball "there for the taking") but does no IV or causal design.
  - (8) No game theory, and no modeling of the defense's leak-out response.
- Its crash measure is team-level and threshold-based: 8, 33 and 5 ft cutoffs, jump shots of at least 15 ft only.

### Gaps
- No full list of later works citing Wiens et al. was available: Google Scholar was not reachable, and Semantic Scholar returned 429.
- The 2012-13 replication mentioned by Grantland was never found in published form.

## Q2. What did Maheswaran et al. (2012, 2014) do?

### Takeaway
Both are SportVU rebounding papers by the USC / Second Spectrum group. They decompose rebounding (where misses go, positioning, crash/box-out value, predictability) but do not study transition defense, the cost of crashing, causality or game theory.

### Cited Findings
- 2012 paper: Rajiv Maheswaran, Yu-Han Chang, Aaron Henehan, Samantha Danesis, "Deconstructing the Rebound with Optical Tracking Data," MIT SSAC 2012. It uses SportVU to study:
  - the non-linear relation between shot location and offensive rebound rate;
  - rebound height;
  - where players "should" position themselves;
  - predictability of which team rebounds (logistic/ML models, accuracy about 77% at release rising to about 87.5% just before the rebound).
  - — [SSAC page](https://www.sloansportsconference.com/research-papers/deconstructing-the-rebound-with-optical-tracking-data); [PDF](https://cdn.prod.website-files.com/68d6be744d7efccc2207f571/68d6be744d7efccc220807a4_SSAC12%20-%20108-sloan-sports-2012-maheswaran-chang_updated.pdf)
- The 2012 paper speculates that three-point attempts "may lead to greater run-outs, which remove a potential defensive rebounder; but this needs to be tested." That is the only transition-adjacent remark, and it is untested. — [PDF](https://cdn.prod.website-files.com/68d6be744d7efccc2207f571/68d6be744d7efccc220807a4_SSAC12%20-%20108-sloan-sports-2012-maheswaran-chang_updated.pdf)
- A blog recap reports that OREB chance is highest within 4 ft and falls about 1 percentage point per foot before rising again beyond about 20 ft. This is secondary; check it against the PDF. — [Thunderous Intentions](https://thunderousintentions.com/2012/03/06/deconstructing-the-rebound-from-the-mit-sloan-sports-analytics-conference)
- 2014 paper: Maheswaran, Chang, Su, Kwok, Levy, Wexler, Hollingsworth, "The Three Dimensions of Rebounding," MIT SSAC 2014.
  - Framework: Rebounding = (Positioning + Hustle) × Conversion.
  - It uses Voronoi-based "real estate" probabilities at the shot and at the rim to define a player-level "Crash" value: the probability added during the ball's flight, regressed on initial positioning.
  - It reports leaders by position group (PF/C vs PG/SG/SF), for example Garnett on defense and Gortat on offense.
  - It cites Wiens et al. as having "investigated strategies for crashing the boards."
  - — [SSAC page](https://www.sloansportsconference.com/research-papers/the-three-dimensions-of-rebounding); [PDF](https://cdn.prod.website-files.com/68d6be744d7efccc2207f571/68d6be744d7efccc22080625_2014_SSAC_The-Three-Dimensions-Of-Rebounding.pdf)

### Inferences
- The 2014 paper is the closest prior work on claim (5)'s first half, because it gives player-level crash skill split by bigs vs wings/guards. It measures only rebounding gain, never the transition or defensive cost of the crasher. So "which positions should crash, net of their transition cost" appears open.
- Neither paper is out-of-sample in the held-out-season sense, uses post-2018 data, or uses causal or game-theoretic methods.

### Gaps
- I did not verify the exact seasons used in the 2014 paper (likely 2012-13 or 2013-14 SportVU). I did not check whether it reports any held-out validation of its metrics.

## Q3. Later papers citing or extending the trade-off (2014–2026), and the 2020–2026 rise of offensive rebounding

### Takeaway
I found no peer-reviewed or conference paper (Sloan 2014–2026, arXiv, JQAS, JSA, IJSSC, PLOS ONE, Frontiers) that re-estimates the crash-vs-transition trade-off with modern (post-2018) tracking data. Later work is either:
- public-data blog analysis (Nylon Calculus, ESPN, Grantland, Substacks);
- one-season 2015-16 tracking work on transition recovery that does not model crashing ("Five Back");
- rebounding-skill models with no transition cost (Kiriazis et al., JQAS 2025);
- non-NBA notational studies (EuroLeague, FIBA).

The 2023–2026 rise in offensive rebounding is documented in journalism and analytics outlets, not in academic papers.

### Cited Findings
- Grantland, Zach Lowe (2013), "Party Crashers": summarizes Wiens et al. and reports that elite offensive-rebounding teams do about as well as anyone in transition defense. This is journalism, not academic. — [Grantland](https://grantland.com/the-triangle/party-crashers-debunking-the-myths-of-offensive-rebounding-and-transition-defense/)
- ESPN (about 2016), "Why are teams bored with boards?": the top five OREB teams of the prior seven seasons ranked about league-average on transition defense. A public-data "chase percentage" proxy was also discussed. Unclear causality. Journalism. — [ESPN](https://www.espn.com/nba/story/_/id/14505051/transition-defense-left-offensive-rebounds-cutting-room-floor)
- Nylon Calculus, Joseph Nation (31 July 2018), "The (updated) math of transition defense":
  - Team-season regressions on 88 teams over 3 seasons using Synergy transition data.
  - OREB% (controlling for total REB%) is significantly linked to higher opponent transition efficiency, and only marginally (p < .10) to transition frequency.
  - No position split, no causal design. Blog, not peer-reviewed.
  - — [FanSided/Nylon Calculus](https://fansided.com/2018/07/31/nylon-calculus-updated-math-transition-defense)
- Nylon Calculus (2020), "Crash the glass or get back on defense." Blog; I saw only the title and URL, not the content. — [FanSided](https://fansided.com/2020/06/08/nylon-calculus-crash-the-glass-or-get-back-on-defense)
- "Five Back: When Does Transition End?" (GitHub fl397, no named authors or venue found):
  - Data: 631 games of public 2015-16 SportVU, 32,153 first FGAs after defensive rebounds or live-ball turnovers.
  - Median time to all five defenders back is 5.63 s.
  - Five back goes with a 17.3 pp lower rim-attempt probability.
  - Explicitly "associations, not causal effects."
  - Does not model offensive crashing, positions, held-out seasons or game theory. Cites Wiens et al. as complementary.
  - — [GitHub](https://github.com/fl397/five-back-transition)
- Kiriazis, Genest & Leblanc (2025), "A Bayesian two-stage framework for lineup-independent assessment of individual rebounding ability in the NBA," JQAS 21(4):303–326:
  - Public NBA data; latent "underlying position" clustering; predictive inference.
  - Measures rebounding ability, not transition cost. Abstract and snippet only.
  - — [De Gruyter, doi:10.1515/jqas-2023-0097](https://doi.org/10.1515/jqas-2023-0097)
- "See It Before You Grab It: Deep Learning-based Rebound Anticipation in Basketball" (arXiv 2512.15386, Dec 2025): a video model that classifies upcoming offensive rebound, defensive rebound or no rebound. No strategy or transition analysis. Snippet only. — [arXiv](https://arxiv.org/html/2512.15386v1)
- Csátaljay, James, Hughes & Dancs (2017), IJSSC: EuroLeague 2011-12 top-8 teams. In notational logistic analysis, the number of attackers contesting the rebound mattered most, with three appearing most effective. Correlational, non-NBA, abstract only. — [SAGE](https://journals.sagepub.com/doi/10.1177/1747954117738900)
- 2019 FIBA World Cup study (J. Physical Education and Sport, 2020): shooting after an offensive rebound is more effective (OR 1.67). Raw association, non-NBA, abstract only. — [ResearchGate](https://www.researchgate.net/publication/348418367_Original_Article_Effect_of_offensive_rebound_on_the_game_outcome_during_the_2019_Basketball_World_Cup)
- Harvard Sports Analysis Collective (2017), "College basketball teams may want to aggressively crash the offensive glass" (NCAA, student blog). The page now returns 404, so content is unverified. — [URL (404)](https://harvardsportsanalysis.org/2017/01/college-basketball-teams-may-want-to-aggresively-crash-the-offensive-glass/)
- Modern rise of offensive rebounding:
  - League OREB% rose four straight seasons to 29.3% in 2024-25, the highest in more than a decade, per NBA.com data cited by [Sportico](https://www.sportico.com/leagues/basketball/2025/2025-nba-season-preseason-offensive-rebounds-1234874025/).
  - The Analyst (Opta) attributes part of the rise to referees allowing more contact. — [The Analyst](https://theanalyst.com/articles/offensive-rebounding-increase-nba-2025-2026)
  - The Athletic, via NBA.com: "teams are crashing boards like never before." — [NBA.com](https://www.nba.com/news/the-athletic-nba-teams-are-crashing-boards-like-never-before-a-call-to-new-zealand-got-things-started)
  - Shax Substack: second-chance scoring bottomed out between 2015-16 and 2020-21. — [Shax](https://shaxnba.substack.com/p/the-two-trends-pushing-nba-offenses)
  - All of these are non-academic.
- Nate Duncan argues the transition cost of offensive rebounding seems smaller than it used to be, and that spatial tracking data is needed to settle it. Podcast/blog. — [Nate Duncan NBA](https://nateduncannba.com/podcast-episodes/offensive-rebounding-transition-defense-evolving-tradeoff/)
- A 2026 INFORMS ORMS Today feature, "Inside the Numbers Game: Analytics and the Next Era of Basketball," surfaced in search. I did not read it, and its relevance is unknown. — [INFORMS](https://pubsonline.informs.org/do/10.1287/orms.2026.01.04/full/)

### Inferences
- Claim (2), a modern-era estimate covering 2018–2026 with the 14-second reset: no academic estimate found. The newest tracking-based trade-off evidence is 2011-12 (Wiens) and 2015-16 for recovery only ("Five Back"). Post-2018 evidence is journalistic or team-season blog regression.
- Claim (1), preregistered or held-out-season test: none found anywhere, academic or blog.
- The 2023–26 rise is an open empirical gap in the academic literature, and a natural motivation for a paper.

### Gaps
- I could not search the full Sloan 2014–2026 paper archive programmatically. Searches surfaced no Sloan paper after 2014 on crash/transition, but a title-by-title archive check was not done.
- Journal of Sports Analytics, Journal of Sports Economics and Frontiers were covered only through general searches and the OpenAlex keyword query; nothing relevant surfaced.

## Q4. Game theory of crashing vs retreating (claim 8)

### Takeaway
I found no paper that models crash-vs-retreat, or the defense's leak-out best response, as a game. Basketball game-theory papers address shot selection, end-of-game decisions and generic tactic matrices.

### Cited Findings
- Skinner & Goldman, "Optimal Strategy in Basketball" (arXiv 1512.05652): a survey of game-theoretic and optimal-strategy ideas in basketball. It treats Wiens et al. only as a risk/reward example and contains no crash/leak-out game model. — [arXiv](https://arxiv.org/pdf/1512.05652)
- Kohli, "On Optimal Offensive Strategies in Basketball" (arXiv 1506.06687): game-theoretic shot selection between 3PT and 2PT, not rebounding. Snippet only. — [arXiv](https://arxiv.org/pdf/1506.06687)
- A 2022 paper in Operations Research and Fuzziology (Chinese): a zero-sum dynamic game over eight offensive by eight defensive generic tactics. Not rebounding. Snippet only. — [Hanspub](https://www.hanspub.org/journal/paperinformation?paperid=54361)
- Ruminski (Mercyhurst; blog summary, 2012): mixed strategies for end-of-game shot choice. Not rebounding. — [Mind Your Decisions](https://mindyourdecisions.com/blog/2012/06/19/game-theory-applied-to-basketball-by-shawn-ruminski/)
- Phil Birnbaum's 2013 blog on Wiens et al. discusses the offense–defense trade-off conceptually. It is a blog, not a formal model, and I did not read its content. — [Sabermetric Research](http://blog.philbirnbaum.com/2013/03/crashing-basket-and-tradeoff-between.html)

### Inferences
- Claim (8), a game-theoretic offense-crash vs defense-leak-out analysis, appears novel in the academic literature as far as these searches reach.

### Gaps
- Not checked: economics working-paper series (SSRN/NBER) on mixed strategies in basketball beyond shot selection.

## Q5. Instrumental variables / causal inference for rebounding (claim 7)

### Takeaway
I found no IV, natural-experiment or other causal design applied to the effect of crashing on offensive rebounds or on transition defense. Wiens et al. name the endogeneity; everyone else is observational.

### Cited Findings
- Wiens et al. explicitly acknowledge reverse causation (players crash when the rebound looks available) and leave it unaddressed. — [PDF](https://public.websites.umich.edu/~wiensj/papers/SSAC2013.pdf)
- "Five Back" states that all its results are "associations, not causal effects." — [GitHub](https://github.com/fl397/five-back-transition)
- Nylon Calculus 2018 uses team-season OLS with a total-REB% control and no causal identification. — [FanSided](https://fansided.com/2018/07/31/nylon-calculus-updated-math-transition-defense)
- The academic rebounding papers surfaced by the IV search are all correlational:
  - Csátaljay et al. 2017 (EuroLeague, logistic): [SAGE](https://journals.sagepub.com/doi/10.1177/1747954117738900)
  - 2019 World Cup offensive-rebound effect (odds ratio): [ResearchGate](https://www.researchgate.net/publication/348418367_Original_Article_Effect_of_offensive_rebound_on_the_game_outcome_during_the_2019_Basketball_World_Cup)
  - "Changes in Defensive Variables Determining Success in the NBA over the Last 10 Years" (Applied Sciences, MDPI, 2024; discriminant analysis, OREB λ = 0.06): [MDPI](https://www.mdpi.com/2076-3417/14/15/6696)

### Inferences
- Claim (7): using a team's lagged crash rate as an instrument, or any causal design for crashing, appears novel. A candidate natural experiment is the 2018-19 14-second reset rule. No paper found exploits it for rebounding strategy.

### Gaps
- No Google Scholar full-text search for terms like "instrumental variable" together with "rebound" was possible. An SSRN/NBER check is recommended before claiming novelty definitively.

## Summary against the five claims

| Claim | Prior academic work found? | Closest prior work |
|---|---|---|
| (1) Preregistered / held-out-season test | None found | Wiens et al. 2013 (in-sample, 2011-12; informal unpublished 2012-13 re-check per Grantland) |
| (2) Post-2018 modern-era estimate | None found (academic) | Nylon Calculus 2018 blog (2015–18 team-season regressions); journalism on the 2023–26 OREB rise |
| (5) Which positions crash, and their transition cost | Partial: crash *skill* by position group in Maheswaran et al. 2014. No *transition cost* by position anywhere | Maheswaran et al. 2014; Kiriazis et al. 2025 (rebounding ability only) |
| (7) Endogeneity / IV / causal design | None; the endogeneity is named but unaddressed in Wiens et al. | Wiens et al. 2013 |
| (8) Game theory of crash vs leak-out | None found | Skinner & Goldman survey (risk/reward framing only) |
