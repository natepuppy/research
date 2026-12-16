# Novelty check: missed-free-throw offensive rebounding (claim 6) and NBA.com "rebound chances" as a crash measure (claim 3)

Searched December 2026, with about 20 web searches and fetches. Paywalled or blocked sources (The Athletic, Cleaning the Glass, the RealGM wiretap, KenPom blog, De Gruyter JQAS) could not be read in full and are flagged where relevant.

## Q1: Prior work on missed-free-throw offensive rebounding as a team strategy or trait

### Takeaway
League-wide offensive rebound rates on missed FTs have been published since at least 2003-04: about 11-14%, roughly half the field-goal rate. Seth Partnow (2015) also showed one team-specific deviation: the Clippers on DeAndre Jordan's misses, at about 21%, roughly double the league rate. I found no public work that does what the new paper does. That means: (a) team FT-OREB rates across all 30 teams, (b) their reliability (split-half or year-to-year), (c) a points-per-game value of moving across the range, or (d) a test showing no transition cost. The basic fact is known. Treating it as a stable team trait, and the valuation, appear new, with moderate confidence.

### Cited Findings
- **82games.com (2003-04, author not named).** League offensive rebound rate by shot type: free throws 13.9%, jumpers 28.5%, close shots 34.4%, dunks 29.6%. Says missed FTs are "tough to get second chances on." League-wide only, with no team split. It supports the new paper's ~13.6% baseline and shows that baseline is not new. — [82games, "NBA Offensive Rebounding studies"](https://www.82games.com/comm13.htm)
- **Seth Partnow, Nylon Calculus / FanSided, 23 Apr 2015, "Missed Free Throws and Rebounding Illuminate Hack-A-Strat".** This is the closest prior work. Uses 2014-15 SportVU rebound logs:
  - Offense rebounded about 11.5% of missed FTs vs 26% of missed FGs, and contested (within 3.5 ft) about 27.5% of missed FTs vs 43% of FGs.
  - FT rebounds are secured about 5.4 ft from the rim, vs 6.3 ft for FGs.
  - Team-specific example: the Clippers rebounded 21.3% of DeAndre Jordan's missed FTs in 2014-15 and 20.6% in 2013-14, about double the league average. They contested 37% of his misses vs 17.1% for other shooters.
  - Concludes teams "generally concede" FT rebounds, probably because of transition risk. Estimates that a 50% increase in FT-OREB rate (to about 16-17%) would add only "about one extra board every ten games," and calls the benefit minimal (his word: speculative).
  - Does not: rank all teams on FT-OREB rate, test stability beyond the single Clippers/Jordan two-season example, value the 8% to 27% range, or measure transition cost on FT possessions. It also frames chasing FT boards as low-value. The new paper's +0.45 pts/game and "no transition cost" findings would partly contradict that framing, which is worth stating. — [FanSided/Nylon Calculus](https://fansided.com/2015/04/23/missed-free-throws-and-rebounding-illuminate-hack-a-strat/)
- **Unverified 2015-16 figure.** A search-engine summary attributed a 10.4% FT-OREB rate (vs 24.7% on FGs) for 2015-16 to some analysis. I could not identify or open the original source, so treat it as unverified. — (search summary only; no URL confirmed)
- **Kirk Goldsberry, about 12% league FT-OREB rate.** A secondary search summary attributes this figure to Goldsberry, but I could not find the primary source. Unverified. — (no primary URL found)
- **Intentional missed FTs.** The literature is about late-game tactics or break-even math, not routine team strategy:
  - McCooeye, Game of Runs (Substack), 1 May 2021, on Canadian U SPORTS college basketball, not the NBA. Break-even analysis says deliberately missing only pays if FT-OREB rate reaches about 80% for an average offense. — [Game of Runs](https://gameofruns.substack.com/p/the-value-of-the-extended-free-throw)
  - LeBron James intentional miss, 2025, an anecdote only. — [Fadeaway World](https://fadeawayworld.net/nba/los-angeles-lakers/why-lebron-james-intentionally-missed-second-free-throw-6-4-seconds-left-against-suns)
  - College "foul up 3" late-game study (NCAA), which touches on lane violations and FT rebounds. Not about team traits. — [arXiv 2402.13289](https://arxiv.org/pdf/2402.13289)
- **KenPom (college) blog.** Reportedly tracked FT-OREB rate over time and noted that it falls sharply in the final minute. I could not read it (HTTP 403), so details are unverified. — [kenpom.com/blog/?p=175](https://kenpom.com/blog/?p=175)
- **Coaching literature (non-analytic).** Recommends attacking lane rebounds on FTs and suggests targets such as 2 OREB per game from FT misses. These are recommendations, not measurements. — [Basketball Growth Mindset](http://basketballgrowthmindset.com/teaching-offensive-rebounding-free-throws/); [Coach Matt Dennis](https://coachmattdennis.com/how-to-get-more-offensive-rebounds-on-missed-free-throws-2/)
- **Nylon Calculus rebound tracking (Whitehead, 28 Jan 2020).** Hand-tracked about 4,000 misses by distance. Explicitly does not cover FT rebounds. — [FanSided](https://fansided.com/2020/01/28/nylon-calculus-nba-rebound-tracking/)

### Inferences
- The new paper should cite 82games (2003-04) and Partnow (2015) for the baseline rate, and Partnow for the first team-specific example (Clippers/Jordan). Its novel parts are: the cross-team distribution (8-27%), reliability (split-half 0.69, year-to-year r≈0.5), the points value, and the null transition cost.
- Partnow's ~11.5% (2014-15) vs the paper's ~13.6% may reflect era (offensive rebounding has risen since about 2021) or definition (last FT only vs all FT misses; team rebounds out of bounds were excluded from the SportVU logs). The paper should reconcile this.
- Partnow's "one board every ten games" for a +50% rate looks inconsistent with ~4.5 missed last FTs per game: +5 points of rate × 4.5 ≈ 0.2 boards per game. His figure may be per-player (Jordan) or the result of a different denominator. The new paper's 0.45 pts/game for an 18-point swing (about 0.8 extra boards per game) is plausible against the 4.5/game base. I did not re-derive Partnow's numbers.

### Gaps
- I could not search inside The Athletic, Cleaning the Glass, Inpredictable, pbpstats or Squared2020 content. None surfaced in open search for FT-OREB team rates. A team-level FT-OREB table may exist in paywalled content, or in pbpstats' filterable data, without a write-up.
- Specific Charlotte, Portland or Houston FT-crash coverage: nothing found.
- No r/nbadiscussion thread with team FT-OREB data surfaced in search. Reddit was not searched directly.
- I could not confirm whether the Wiens et al. or Maheswaran Sloan papers (see Q2) include FT rebounds. Both appear to be FG-focused.

## Q2: Prior work using NBA.com tracking "rebound chances", "contested rebounds" or "adjusted/deferred chances" to measure crashing and value it

### Takeaway
Rebound chances and contested or deferred chances are widely used in player-level rebounding-skill metrics:
- BBall Index talent grades
- the "ERI" blog model (2023)
- Partnow's SportVU "chase%"

Crash-vs-transition tradeoff work exists, but it uses proprietary SportVU or Second Spectrum data or hand-tracking, not NBA.com public team rebound chances:
- Partnow 2016
- Wiens et al., Sloan 2013
- Whitehead 2020

I found no published work that uses public team OREB chances per own miss as a team crash-rate measure and links it to net rating or defensive cost. That use appears new, with moderate confidence. Its closest conceptual predecessor is Partnow's lineup "rebounding aggression factor" (2016).

### Cited Findings
- **NBA.com glossary definitions.** These matter for the paper:
  - OREB Chances: a player has a chance "if they are the closest player to the ball" at any point from when the ball crosses below the rim until it is rebounded.
  - Deferred REB Chances: the player had a chance but deferred to a teammate.
  - Adjusted REB Chance %: REB / (REB Chances − Deferred).
  - Contested Rebound: an opponent within 3.5 ft of the rebounder.
  - Note: the current glossary defines a chance as "closest player to the ball," not "within 3.5 ft." The 3.5-ft threshold belongs to *contested* rebounds and to the older SportVU chase/contest definition. The new paper's description ("within 3.5 feet") should be checked against this. — [NBA.com Stat Glossary](https://www.nba.com/stats/help/glossary)
- **Seth Partnow, Nylon Calculus, 5 Apr 2016, "Deep Dives: Investigating Rebound Tradeoffs".** Closest methodological predecessor:
  - Uses 2014-15 SportVU "offensive rebound chase%" (share of opportunities where a player was within 3.5 ft when the rebound was secured).
  - Sums player chase% into lineup "rebounding aggression factors" and regresses OREB% on them, controlling for shot location.
  - Finds about 3 extra contests per extra OREB (about 7 per extra DREB).
  - Finds a correlation between chasing and opponent transition frequency (shots in the first 7 seconds), but explicitly leaves the defensive cost for future work.
  - Does not link to net rating.
  - Notes the SportVU log format was discontinued, which limits replication. — [FanSided](https://fansided.com/2016/04/05/deep-dives-investigating-rebound-tradeoffs/)
- **Todd Whitehead, Nylon Calculus, 8 Jun 2020, "To crash the glass or get back on defense?".** Hand-tracked positions on 277 rebounds (Lakers vs Thunder, 2019-20), with Second Spectrum OREB chances for individuals.
  - Links positioning to fast-break points allowed.
  - Lakers: 28% OREB, 16.5 fast-break points allowed per 100. Thunder: 22% OREB, 10.5 per 100.
  - Danny Green vs Terrance Ferguson: +0.84 vs −2.00 points per 100 misses, a net of about −1 per 100 misses.
  - Small sample, no net rating, and team crash is not measured via public rebound chances. — [FanSided](https://fansided.com/2020/06/08/nylon-calculus-crash-the-glass-or-get-back-on-defense/)
- **Wiens, Balakrishnan, Brooks & Guttag (MIT), MIT Sloan SAC 2013, "To Crash or Not To Crash".** Title from memory; search results referenced only "the MIT study" by these authors.
  - Uses SportVU positions to relate the number of crashers to OREB and transition defense.
  - Secondary summaries say crashing usually pays off, with the payoff depending on how many crash and how they get back.
  - This is the canonical crash-vs-transition paper, but it predates the public rebound-chances stat and uses proprietary tracking. — referenced via [Nate Duncan NBA podcast page](https://nateduncannba.com/podcast-episodes/offensive-rebounding-transition-defense-evolving-tradeoff/) and [Illinois Loyalty forum](https://www.illinoisloyalty.com/post/to-crash-or-not-to-crash-transition-def-v-off-rebounding.23005/). I did not fetch the primary paper.
- **Maheswaran et al., Sloan SAC 2014, "The Three Dimensions of Rebounding"** (positioning, hustle, conversion; SportVU Voronoi-based), and **Maheswaran et al. 2012, "Deconstructing the Rebound with Optical Tracking Data"**. Both cover player rebounding ability and crash value per player from raw tracking. Neither uses NBA.com public chances or team crash vs net rating. — [Sloan: Three Dimensions](https://www.sloansportsconference.com/research-papers/the-three-dimensions-of-rebounding); [Sloan: Deconstructing](https://www.sloansportsconference.com/research-papers/deconstructing-the-rebound-with-optical-tracking-data)
- **BBall Index rebounding talent grades** (methodology page, about 2018):
  - Use NBA tracking adjusted rebound chance % (deferred removed), volume-adjusted, with contested rebounds double-weighted, plus on/off rebounding data. Offensive grades add Synergy putbacks.
  - Player-level skill, not a team crash/effort rate, and not linked to defensive cost.
  - BBall Index also has an "Offensive Rebounding Impact" metric (Four Factor forecast article), with the formula not shown. — [BBall Index methodology](https://www.bball-index.com/explaining-defensive-rebounding-talent-grades/); [BBall Index Four Factor forecast](https://www.bball-index.com/four-factor-forecast/)
- **"matank15", A Jump Shot in the Dark, 3 Jul 2023, "Quantifying the NBA's Most Impactful Rebounders Using Tracking Data".**
  - Regresses 3-year ridge-regressed rebounding rate on NBA.com tracking (contested and uncontested OREB/36, height).
  - Adjusted OREB chance % was tested and dropped from the offensive model.
  - Player-level, with no net rating or defensive cost.
  - Notes NBA.com changed its boxout methodology after 2018-19. — [Jump Shot in the Dark](https://jumpshotinthedark.com/2023/07/03/quantifying-the-nbas-most-impactful-rebounders-using-tracking-data/)
- **Bayesian two-stage framework for lineup-independent individual rebounding ability, JQAS (De Gruyter), DOI 10.1515/jqas-2023-0097.** Peer-reviewed, individual rebounding ability. I could not read the full text (HTTP 405), so whether it uses NBA.com rebound chances is unverified. — [doi.org/10.1515/jqas-2023-0097](https://doi.org/10.1515/jqas-2023-0097)
- **Team OREB chances are publicly tabulated** (for example by fantasy sites), so the raw stat is accessible. That is not analysis. — [fantasyteamadvice.com](https://fantasyteamadvice.com/nba/stats/team-stats/tracking/team-offensive-rebound-chances-per-game)
- **Recent crash coverage uses Second Spectrum "crashers", not public chances.** A RealGM wiretap (about 2025, summarising another outlet) reports that the Rockets win 56.3% of OREBs when sending 3+ crashers, and that 16 teams recover more than half of misses on 3+ crasher plays. Known only from the search snippet; the page returned 403. — [RealGM](https://basketball.realgm.com/wiretap/283074/NBA-Teams-Embrace-Aggressive-Offensive-Rebounding-Strategy-as-League-Wide-Trend-Surges)
- **Home-court and OREB-chance conversion analysis** (office-of-second-looks). The search snippet says it used tracking data from 2013-14 on, with the home edge in converting OREB chances falling from about 1.2 to 0.2 percentage points. The page returned 404, so this is unverified. — [office-of-second-looks.com](https://www.office-of-second-looks.com/nba-home-court-mystery-on-the-glass/)
- **Critiques of the stat:**
  - Partnow (2016) notes that rebound chances already embed "some measure of getting near the ball," that luck matters, and that failed attempts to reach the ball are invisible in public data. — [FanSided 2016](https://fansided.com/2016/04/05/deep-dives-investigating-rebound-tradeoffs/)
  - A Biyombo piece (2016) notes chances include luck about where the ball bounces. — [FanSided 2016 Biyombo](https://fansided.com/2016/05/23/bismack-biyombo-grabs-rebounds/)
  - A low-authority blog notes the 3.5-ft and "closest player" thresholds are arbitrary, and that the deferred-chance stat exists because raw chances penalise correct play. — [crickettaken.in](https://crickettaken.in/blog/nba-tracking-data-explained)
  - Methodology changes (boxouts after 2018-19) limit time series. — [Jump Shot in the Dark](https://jumpshotinthedark.com/2023/07/03/quantifying-the-nbas-most-impactful-rebounders-using-tracking-data/)

### Inferences
- For claim 3, the paper should cite Partnow 2016 (lineup aggression from chase%, with transition correlation), Wiens et al. 2013 and Whitehead 2020 (the crash-vs-transition tradeoff) as predecessors. Its novelty is using public team-level OREB chances per own miss as the crash proxy and linking it to net rating or defensive cost at scale.
- Key validity critique for the paper to address: "closest player to the ball" chances mix positioning and luck. They partly mechanically include successful rebounds (every OREB is a chance), so OREB chances per miss is correlated with OREB% by construction. The paper should show the crash measure is not just a relabelled OREB%. One option is a residual of chances given OREB, or using non-converted chances.
- The definitional mismatch matters: chances are "closest player" (current glossary), not "within 3.5 ft" (contested/SportVU). The paper's text should match the glossary.

### Gaps
- Could not verify whether Seth Partnow (The Midrange Theory, 2021; The Athletic columns), Krishna Narsu, or Cleaning the Glass published a team crash metric built on public rebound chances. These are paywalled or book content, and nothing surfaced in open search.
- I did not fetch the primary Wiens et al. 2013 Sloan paper. Its title, method and results are from memory plus secondary summaries.
- No academic paper found (Google Scholar or arXiv not searched exhaustively) that cites NBA.com rebound chances as a team effort measure tied to net rating. Absence is moderately confident, not certain.
