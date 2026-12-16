# After-offensive-rebound play choice (putback vs kick-out three vs reset) under the 14-second reset: novelty check

Claim being checked: under the 14 s reset (2018-19 on), resetting (no shot within 8 s of the OREB) scores about 0.18 PPP less than a quick kick-out three, in 2025-26 and in held-out 2024-25. The gap holds after controls for miss distance, rebounder, time, score and team. Putback about 1.5, kick-out 3 about 1.36, reset about 1.17.

Research limits: about 15 tool calls. Several key pages (ESPN 2016, stevenliao.me, gregreda.com, inpredictable.com, hoopsjunkie.io) failed to fetch (503/403/ECONNRESET), so I only have search-result summaries for them. They are flagged below. Paywalled sources (The Athletic, CTG team pages, Synergy, BBall Index) were not searched in depth.

## Q1: Has anyone published putback vs kick-out-three efficiency after offensive rebounds?

### Takeaway
Yes, in descriptive and mostly pre-2018 form. Several blogs and articles report that threes shot soon after an OREB go in at a higher rate, and that shots right after an OREB beat restarts. I found no published, controlled, possession-level PPP comparison of putback vs quick kick-out three vs reset, and none in the 14 s era. The *direction* of the claim is foreshadowed. The *measurement* (a PPP gap with controls, an out-of-sample check, and the post-2018 era) appears to be new.

### Cited Findings
- **Greg Reda, "3-pointers after offensive rebounds," 26 Dec 2013** (play-by-play data). Threes attempted within 7 seconds of an OREB were more accurate than other threes, but "the absolute difference in 3P% is small." The post-OREB group came out better in about 83% of bootstrap/simulation draws. It measures 3P% only, not PPP vs putback/reset, and is pre-14 s. — [Greg Reda](http://www.gregreda.com/2013/12/26/three-pointers-after-offensive-rebounds/) (page did not load; details from search summary only)
- **ESPN, "Why are teams bored with boards?" (story id 14505051, about Jan 2016; author probably Kevin Pelton, unverified).** Over the previous two seasons, teams shot about 39.5% "on 3s attempted one pass after an offensive rebound," well above league average. — [ESPN](https://www.espn.com/nba/story/_/id/14505051/transition-defense-left-offensive-rebounds-cutting-room-floor) (503 on fetch; figure from search summary). This is the closest prior "kick-out three" stat, but it is 3P% only and pre-2018.
- **Steven Liao, "NBA: how does the rise of the 3-pointer impact offensive rebounding strategy?" (2015-16 SportVU data; date not verified).** The search summary says shots taken immediately by the offensive rebounder had higher FG% and eFG% than both first shots and restarts. Restarting the offense after an OREB produced many more threes. The author suspects the defense collapses to the rim and leaves kick-out shooters open. OREBs off short misses did not produce significantly higher PPP than OREBs off missed threes. — [stevenliao.me](https://stevenliao.me/post/offensive_rebounding_strategy/) (fetch failed twice; based on search summary only, so verify before citing). **This is the closest prior work to the putback/kick-out/restart split.** It appears to be shot-level FG%/eFG% with no controls, from a single pre-14 s season.
- **Squared2020, "Second Chances and the Rebounding Specialist," 2 Oct 2018.** Points per offensive rebound (PPOR) by rebounder: Brook Lopez 1.39, Karl-Anthony Towns 1.37, DeAndre Jordan 1.11, Andre Drummond 1.03, Steven Adams 0.93. Putback shares: Drummond about 73% (58% FG), Jordan about 62% (117/205), Adams 55% (213/384, others often kicked out), Towns 57%, Giannis 64%, Westbrook under 50% ("cycle-the-offense"). It is rebounder-level, with no PPP split by play choice and no timing analysis. — [Squared2020](https://squared2020.com/2018/10/02/second-chances-and-the-rebounding-specialist/)
- **Cleaning the Glass "Play Context" guide.** It defines "putbacks" as plays "immediately after an offensive rebound before the defense gets set." This includes tips, the rebounder going back up, and *rebounder passes where the play ends within a few seconds*, so **quick kick-outs are lumped in with putbacks**. "An offensive rebound that is pulled out, allowing the defense to recover, just creates another halfcourt play." It reports Pts/Miss, Plays/Miss and Pts/Play for putbacks. It does not separate tips vs kick-outs vs resets. — [CTG guide](https://cleaningtheglass.com/stats/guide/league_context). This matters: CTG data already shows putback-context (fast) vs halfcourt efficiency at team level, but it merges kick-out threes with tips.
- A CTG piece cited in search results says the average possession after an OREB produces 1.13 points vs 0.97 for an average first-shot halfcourt possession. — [via search summary; exact CTG article not identified](https://cleaningtheglass.com/)
- **pbpstats (Darryl Blackport).** `is_putback` means a 2-pt attempt within 2 s of the OREB by the same player who got the rebound, and `seconds_since_previous_event` is also available. The tools could build the split, but I found no published pbpstats analysis of kick-out vs reset PPP. — [pbpstats docs](https://pbpstats.readthedocs.io/en/stable/_modules/pbpstats/resources/enhanced_pbp/field_goal.html); [Blackport PBP shot-quality model, 3 Sep 2018](https://darrylblackport.com/posts/2018-09-03-pbp-shot-quality-model/) (uses putback as a feature)
- **HoopsJunkie "Play Contexts" methodology page.** Defines a putback as a second-chance play ending in a shot or turnover within 3 s of the OREB, and covers shot-clock contexts. — [hoopsjunkie.io](https://hoopsjunkie.io/methodology/play-contexts) (403; definition from search summary). Putback windows differ across sites: pbpstats 2 s, HoopsJunkie 3 s, Hoop-Math (NCAA) 4 s, CTG context-based.
- Team-level second-chance 3P% does appear in blogs, e.g. 2022-23 Raptors 34.25% on second-chance threes (20th) and Grizzlies 39% on the most such threes. These are descriptive with no reset comparison. — [SDPN, 17 Apr 2023](https://sdpn.ca/2023/04/17/secret-playoff-success-2023-offensive-rebounding/)
- NBA.com reports second-chance points (team/player) and Synergy/NBA.com has a "Putbacks" play type, but neither separates kick-out threes from resets (general knowledge; not fetched this session, so treat as unverified).

### Inferences
- Novelty cannot rest on "first to show kick-out threes after OREBs are efficient." That has been noted since 2013-2016 (Reda, ESPN, Liao). The defensible novelty is: (a) the reset (no shot within 8 s) as an explicit third choice with its own PPP; (b) possession-level PPP, not FG%/3P%; (c) the post-2018 14 s era (2024-25 and 2025-26); (d) controls for miss distance, rebounder, time, score and team; (e) out-of-season replication.
- The paper should cite CTG's putback context explicitly and explain how its "kick-out three" category differs, because CTG's putback Pts/Play already includes quick kick-outs.
- Liao's finding (restarts produce more threes, but immediate shots are more efficient) is the nearest precedent and should be cited and distinguished.

### Gaps
- Could not read ESPN 2016, Liao, Reda or HoopsJunkie in full. Exact numbers, author and dates should be checked manually.
- Did not search The Athletic (Seth Partnow, John Hollinger), The Ringer (Zach Kram), BBall Index, Thinking Basketball, or Owen Phillips/The F5 in depth. Any could hold a 2019-2026 piece on second-chance threes. Partnow's book *The Midrange Theory* (2021) discusses offensive rebounding, and I could not verify whether it covers kick-out vs reset.
- Synergy putback PPP figures are behind login and were not checked.

## Q2: Has anyone analysed the 2018 14-second reset's effect on post-OREB play (pace, shot timing, efficiency)?

### Takeaway
Only descriptively in the first months, plus one league-level pace time-series paper. No study I found estimates how the 14 s reset changed the *value* of resetting vs attacking after an OREB.

### Cited Findings
- **Jake Fischer, "14 Seconds or Less: How the NBA's New Offensive Rebound Shot Clock Has Changed Basketball," Sports Illustrated, 27 Nov 2018.** Citing player-tracking data: more than 90% of second-chance shots historically came within the first 14 s. Teams now take post-OREB shots 0.6 s faster, 11.4 s to the first shot. Three-point rate after OREBs rose about 2%. Players hit "2.5% fewer triples following offensive rebounds" (vs +0.5% on twos). Includes coach quotes (Kerr, D'Antoni). It covers early-season 2018-19 only and has no PPP by play choice. — [SI](https://www.si.com/nba/2018/11/27/offensive-rebound-14-second-shot-clock-steve-kerr-mike-dantoni-warriors-rockets-andre-drummond)
- **inpredictable (Mike Beuoy), "The NBA's new shot clock rule and its effect on pace," Sep 2018.** A pre-season projection: only about 6% of OREB possessions lasted more than 14 s, so the pace effect would be small. The WNBA's 14 s rule cut OREB-possession length by about 8%. — [inpredictable](https://www.inpredictable.com/2018/09/the-nbas-new-shot-clock-rule-and-its.html) (fetch failed; numbers from search summary)
- **Quin Snyder (Utah), quoted in ESPN/press coverage, 2018:** the rule barely matters during the game "because most putbacks are shot before that 14 seconds anyway," but it matters late in games. — [ESPN, 2018](https://www.espn.com/nba/story/_/id/24454530/nba-expected-pass-rule-changes-including-changing-shot-clock-14-seconds-offensive-rebound) (from search summary)
- Rule facts: approved by the Board of Governors on 21 Sep 2018, effective 2018-19. It was already used in the G League (2016-17), WNBA (2016) and FIBA (2014). — [NBA.com](https://www.nba.com/news/nba-board-governors-approves-rule-changes)
- **Cui S, Yang Z, Du H, Liu R, Liu S. "Shot-location polarization and post-2018 pace stabilization in the NBA: Evidence from 21 seasons of team and shot-coordinate data (2004-2025)." *PLoS One* 2026;21(9):e0358360. doi:10.1371/journal.pone.0358360.** Uses an interrupted time series with a 2018-19 break. Pace jumps by about 4.27 possessions, followed by a net slope of about -0.26 per season. The authors say this is temporal alignment, not causal, and suggest the shorter reset *may* encourage earlier action without testing it. It does **not** analyse post-OREB shot selection, putbacks, kick-out threes, or PPP after OREBs. ORB% appears only as a team-season predictor. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13588525/)

### Inferences
- The SI piece reports that post-OREB 3P% *fell* slightly in early 2018-19. This mildly conflicts with the older ESPN and Reda finding that post-OREB threes beat average. The new paper should note this. The SI numbers are a small early-season sample and probably not comparable in definition.
- The 14 s reset weakens the "reset" option, since less clock is left for a full new possession. That gives a mechanism for the claimed reset penalty, and no one appears to have quantified it.

### Gaps
- No academic paper found (JQAS, J. Sports Economics, Sloan, arXiv) that uses the 2018 rule as a natural experiment on post-OREB behaviour or efficiency. Not exhaustively searched; Sloan paper lists 2019-2025 were not checked one by one.

## Q3: Shot-clock usage / early vs late shots after OREBs, and how general shot-clock papers relate

### Takeaway
The general shot-clock and optimal-stopping literature establishes that expected shot value falls with elapsed clock and that teams roughly follow an optimal reservation threshold. None of it studies the post-OREB sub-possession or the 14 s reset specifically.

### Cited Findings
- **Goldman M, Rao JM, "Optimal stopping in the NBA: Sequential search and the shot clock,"** published in *Journal of Economic Behavior & Organization* (2017). Earlier versions: SSRN "Optimal Stopping in the NBA: An Empirical Model of the Miami Heat" and the "Tick Tock Shot Clock" working paper. Lineups set a reservation shot value equal to the continuation value of the possession at each second. They mostly track it, with errors of too low a threshold and excess steepness. — [SSRN](https://doi.org/10.2139/ssrn.2363709); [ResearchGate](https://www.researchgate.net/publication/272302033_Tick_Tock_Shot_Clock_Optimal_Stopping_in_NBA_Basketball). Volume and pages are unverified (I believe vol. 136, 2017; check). These are pre-2018 data, so the post-OREB clock was a 24 s reset. I could not confirm how they handle OREB resets.
- **Sandholtz N, Bornn L, "Markov decision processes with dynamic transition probabilities: an analysis of shooting strategies in basketball"** (arXiv 1812.05170; later in *Annals of Applied Statistics*, 2020, unverified). Uses an MDP of possession and shot policy and simulates altered shooting strategies. It is not post-OREB specific. — [arXiv](https://arxiv.org/pdf/1812.05170)
- **Tim Xin, "The Value of Pace in the NBA,"** Berkeley undergraduate honors thesis. Points per shot fall monotonically with elapsed time, and continuation value rises with remaining clock. — [Berkeley](https://econ.berkeley.edu/sites/default/files/Xin.pdf)
- **Arxiv 1107.5793 (2011, physics.soc-ph).** Models expected points per possession as a function of shot-clock time, with NBA about 0.86 per possession. This is a model-based estimate. — [arXiv](https://arxiv.org/pdf/1107.5793). Related: Skinner B, "The problem of shot selection in basketball," *PLoS One* 2012 (not fetched; cite after checking).

### Inferences
- These papers give the theory for the claim. An OREB under a 14 s reset is a sub-possession with a shorter horizon and a temporarily scrambled defense. Optimal-stopping logic implies a lower reservation threshold early, when the defense is unset, and a lower continuation value for resetting. The new paper can frame the 0.18 PPP gap as an empirical test of this. Prior papers do not condition on post-OREB state.

### Gaps
- Did not verify whether Goldman & Rao drop or treat post-OREB clock segments. This is worth checking in the paper's data section.

## Q4: Second-chance possession value models (EPV etc.)

### Takeaway
EPV and Markov possession models include offensive rebounds as a continuation state but do not report the value of after-OREB choices.

### Cited Findings
- **Cervone D, D'Amour A, Bornn L, Goldsberry K, "A Multiresolution Stochastic Process Model for Predicting Basketball Possession Outcomes,"** *JASA* 2016 (arXiv 1408.0777; earlier Sloan 2014 "POINTWISE"). EPV is a continuous-time expected-points estimate from SportVU tracking. Rebounds enter as transitions, and I found no reported analysis of post-OREB choice (only abstract-level check). — [arXiv](https://arxiv.org/pdf/1408.0777)
- **Duma N, Benaharon L, "Efficient Frontier Optimization of NBA Shot Selection Using Markov Reward Processes," arXiv 2607.02933, 3 Jul 2026.** Values shot mixes, including "continuation after offensive rebounds," but per the abstract does not separate putback/kick-out/reset or address the 14 s reset. — [arXiv](https://arxiv.org/abs/2607.02933). This is very recent and the closest Markov framing, so it should be cited and differentiated. Only the abstract was checked.
- **Nick Arnosti, "How Valuable is an Offensive Rebound?", 15 Dec 2019.** A closed-form toy model: V = p/[p+(1-p)(1-α)] under NBA rules. No data and no play-choice split. — [blog](https://nickarnosti.com/blog/offensiverebounds/)

### Gaps
- Full texts of Cervone et al. and Duma & Benaharon were not read. Low but nonzero chance they contain a post-OREB breakdown.

## Q5: "Reset vs attack after OREB" in coaching/analytics writing 2018-2026

### Takeaway
Coaching commentary treats it as a known trade-off (kick it out vs go back up vs pull it out), but I found no practitioner quantification of resetting vs attacking in PPP.

### Cited Findings
- Fischer/SI (2018): Detroit's secondary options after Drummond OREBs were pick-and-rolls and kick-outs to shooters, and no kick-out efficiency was given. — [SI](https://www.si.com/nba/2018/11/27/offensive-rebound-14-second-shot-clock-steve-kerr-mike-dantoni-warriors-rockets-andre-drummond)
- Squared2020 (2018) labels Westbrook a "cycle-the-offense" rebounder (puts back under half of his OREBs) vs immediate-putback bigs. This is a qualitative reset vs attack distinction. — [Squared2020](https://squared2020.com/2018/10/02/second-chances-and-the-rebounding-specialist/)
- Fox Sports 640, "The Blueprint: How Offensive Rebounding Is Fueling a Historic Scoring Season" (about 2025-26). Calls the kick-out three a high-percentage shot "at least statistically" without giving figures. This is opinion. — [Fox Sports 640](https://www.foxsports640.com/the-blueprint-how-offensive-rebounding-is-fueling-a-historic-scoring-season/)
- The 2023 offensive-rebounding revival was covered by theScore and CBS Sports, which focus on crash rates and transition-defense trade-offs, not post-OREB play choice. — [theScore](https://www.thescore.com/nba/news/2536613); [CBS Sports](https://www.cbssports.com/nba/news/examining-the-acceptance-and-abandoment-crashing-the-glass-on-offense/)
- Coaching Clipboard (16 Mar 2016) covers crash vs get-back, not post-OREB choice. — [coachingclipboard.org](https://coachingclipboard.org/2016/03/16/transition-defense-or-offensive-rebound/)
- 3x3 FIBA: a Spanish-language paper on shot effectiveness after an OREB in 3x3 basketball (ResearchGate, about 2024) exists but is not NBA. — [ResearchGate](https://www.researchgate.net/publication/385044432_Efectividad_del_tiro_despues_de_un_rebote_ofensivo_y_su_impacto_en_el_exito_del_equipo_en_baloncesto_3x3)

### Inferences
- Suggested novelty wording: "To our knowledge, prior work has reported shooting percentages on threes shortly after offensive rebounds (Reda 2013; ESPN 2016; Liao, 2015-16 data) and team-level putback efficiency (Cleaning the Glass), but no study has estimated the points-per-possession value of resetting versus attacking after an offensive rebound under the 14-second reset, with controls and out-of-season validation." Avoid "first to show kick-out threes are efficient."

### Gaps
- Paywalled outlets (The Athletic, CTG articles, BBall Index, Synergy) were not checked. A 2019-2026 piece there could contain a similar PPP split. This is the main residual risk to the novelty claim.
