# Lab notebook

Dated findings, newest first. Include numbers and the config that produced them (model, seed, parameters, commit). This is the raw material for the blog posts and the technical report. Record negative results too.

Entry template:

```
## YYYY-MM-DD: short title
- Question:
- Setup (models, data, seed, commit):
- Result (numbers):
- What it means / next step:
```

## 2026-12-21: the sampling-mismatch detector passed an arm it should have flagged

- Question: the report's Section 7.8 says the Sonnet arm misses the local measurement
  configuration on **two axes**, temperature and reasoning. `eval/hosted_report.py` prints that
  caveat from the recorded config at render time. Do the two agree?
- Setup: re-ran `eval/hosted_report.py` against the four hosted run files on disk and read its
  caveat beside the prose it is supposed to produce. No run was repeated and no run file
  changed.
- Result: **they did not agree. The script said one axis and named only temperature.**
  `sampling_caveat()` tested `reasoning is None` for "will not disable" and
  `reasoning == {"enabled": False}` for "asked for and fine". The Sonnet arm recorded
  `reasoning={'effort': 'low'}`, which matches neither, so it fell through both clauses in
  silence and the arm was reported as matching on an axis it missed. Fixed by making
  *anything other than* `{"enabled": False}` a miss and printing the setting it ran at; the
  script now prints `2 axes` and names `reasoning ... it ran at effort=low`. The 14b and 32b
  rungs, which do record `{"enabled": False}`, still print the matching message, and the
  ladder table is unchanged.
- Also corrected in the same pass, all found by re-deriving the prose from the run files:
  `reasoning_tokens` is 0 over **2,982** calls and not 2,822, and **only the 32b rung carries
  the field at all** (the 14b endpoint returns it on 0 calls), so "the Qwen rungs match local"
  had evidence for one rung; the repeated-page rate quoted in Section 5.5 was 55.5%, the dev
  figure, where Section 7.6 it cites says 56.6%; the concurrency range in Appendix A.3 was
  1.71x to 1.75x against 1.63x to 1.75x in two other sections; and Table 10 omitted two of the
  nine run-file-detectable MAST modes, one of which (FM-2.3 task derailment, V3 **0.0** against
  V1's 1.8) contradicted the sentence under it calling step repetition the only mode V3 leads.
- What it means: **the detector only knew the failures it was written for, and a detector like
  that reads like a pass.** The structural defence this project adopted after D53, computing a
  caveat at render time instead of carrying it in prose, is exactly what was in place here, and
  it produced a *wrong* caveat rather than a stale one, which is harder to catch because it
  looks freshly computed. The prose was right and the instrument was wrong, which is the
  reverse of this project's usual direction and worth recording for that reason alone. Running
  total: **twenty-four against one** genuine product bug.
- Next step: none outstanding. The new branch prints the setting an arm actually ran at, so a
  future reasoning config nobody anticipated is reported rather than silently accepted.

## 2026-12-21: the test suite could not run on a machine without the dataset

- Question: the suite is 572 tests and passes in about 2 s here, which was taken as evidence
  that it needs nothing on disk. Does it? The claim had only ever been checked on the machine
  that has `data/`, which is the one machine that cannot test it.
- Setup: cloned the repository into an empty directory with no `data/` and no model weights,
  then ran `uv run pytest`. Nothing else changed.
- Result: **collection failed outright.** `eval/hosted_report.py` and `eval/heldout_report.py`
  both ran `ATTRS = load_attributes(load_config())` at module scope, which opens the SQLite
  catalogue on import. `tests/test_replay.py` imports `hosted_report`, so pytest died with
  `sqlite3.OperationalError: unable to open database file` before a single test executed.
  With that fixed by loading the catalogue lazily behind a cached `attrs()`, two further
  tests failed rather than skipped, because they genuinely exercise the real catalogue:
  `test_a_missing_image_is_a_404_not_a_crash` and
  `test_s2_bills_its_model_call_to_the_architecture_that_chose_it`. Both now take a
  `catalogue` fixture (`tests/conftest.py`) that skips when the database is absent.
  **570 pass and 2 skip without the dataset; 572 pass with it.** Both reports produce
  byte-identical output on the real run files.
- What it means: two defects, one incident, and **it is an apparatus fault of the most
  familiar shape in this project: a property asserted about the instrument, never measured,
  and false.** The suite's independence from the dataset was a claim in the README, not a
  tested fact, and the only environment that could falsify it was the one nobody ran. Running
  total: **twenty-three against one** genuine product bug.
- Next step: none outstanding. The guard is a fixture rather than a convention, so the next
  catalogue-backed test inherits it.

## 2026-12-04: the ladder becomes watchable, for nothing

- Question: section 4.9 says the specialist team's gap to the single agent rises with the
  thinker, and that is four numbers in a table. Can it be *shown*? A live hosted demo is the
  obvious answer and it is unavailable: the spendable balance is ~$0.001 and was not topped
  up, so the arms cannot be re-run at any price.
- Setup (models, data, seed, commit): `eval/replay.py`, `eval/replay_server.py`,
  `web/replay.{html,js}`, 12 tests on synthetic run data. Reads the four finished arms off
  disk, restricted to seed 17 on every side because the hosted rungs ran one seed. Page scores
  recomputed from `shown` with the gate's own `constraint_precision_at_k` at k=5, never read
  from a field. No model, no GPU, no Ollama, no credit.
- Result (numbers): 480 sessions available across 4 arms x 3 variants, 40 targets both arms
  ran. The clearest example is **`7821565-301558`** (easy; women's leather ankle boot with a
  zipper), V3 on both sides: hosted `sonnet-5-5` climbs **0.2, 0.4, 0.4, 0.6, 0.8, 1.000**
  over six turns while local `qwen3:8b` wanders **0.2, 0.0, 0.2, 0.2, 0.2, 0.4** and ends at
  0.4. At turn 6 the hosted page is five of five and the local one three of five, and the
  hosted turn is also *faster* (5,405 ms against 6,654 ms) because it stopped composing.
  Widest end-to-end gap is `7984070-14654` at 1.000 against 0.200.
- What it means / next step: **the refinement story is the demo.** The thing a better thinker
  buys V3 is not a better first page -- turn 1 is 0.2 on both -- it is *convergence*: each turn
  improves on the last. That is invisible in any single number and obvious in six frames.
  Two incidental confirmations, neither sought: **`satisfied@5` reads "yes" on both arms** of
  that target while the page scores are 1.000 and 0.400, which is D52's saturation argument
  rendered rather than argued; and the target list is ranked by gap on the server, so the
  default example is chosen by the data rather than by eye. D65. Costs nothing to re-run,
  which is the point.

## 2026-12-04: V4 reaches the browser, a milestone after it won

- Question: the UI serves V0 to V3. V4 is the one architecture in the study that beat what it
  replaced. Why can nobody click it?
- Setup (models, data, seed, commit): `src/shoesearch/api/`, `qwen3:8b` through Ollama, the
  real 50,066-item catalogue and FAISS index, two-turn smoke per branch at `ce867e2`.
- Result (numbers): **two hand-written variant lists had drifted.** `app.VARIANTS` and the
  server's `--variant` choices were separate tuples; V4 was in neither, and adding it to one
  would have produced a variant that can be constructed and cannot be asked for. The server
  now takes `app.VARIANTS` directly. Smoked end to end: the V0 branch answers in **9 ms** and
  the V1 branch in **5.4 s over 2 model calls**, the classifier prints its reason per turn
  (`parse adds a constraint` -> V0, `nothing in the vocabulary matched` -> V1), and
  `--variant v4` starts and serves a session. 557 tests.
- What it means / next step: both branches are built through `build_architecture` itself, so
  the browser routes between **exactly** the V0 and V1 it would otherwise serve rather than
  near-copies of them, which is D51's point arriving in the product. The classifier reads its
  vocabulary off the V0 branch that already built it, so the two cannot disagree about what a
  turn said and the catalogue is not queried twice at startup. The routing decision gets the
  app's tracer, so the span D54 reports on is emitted in the browser too.
- **One latent divergence fixed in passing**: the browser's V0 took `top_k` from the
  constructor default (10) while the harness took it from the config (also 10). It fixes
  nothing today and stops the served V0 from quietly becoming a differently-configured V0 the
  first time the config moves. **Not a fault**, since nothing was ever wrong; it is the
  *shape* of D44, which came out of this same file, and the five new tests exist because this
  file had almost no coverage for the same reason it had that bug.

## 2026-12-04: a spending cap is not a balance, and the ladder closes at three rungs

- Question: rung 3 was still refused with `limit_remaining` reading $10.96. Was the account
  out of money after all, and if so why did the two cheaper rungs run?
- Setup (models, data, seed, commit): `GET /api/v1/key`, then a bracket of single live calls
  against `qwen/qwen3-14b` varying only `max_tokens`, so the only thing changing between an
  accepted and a refused request is the size of the credit reservation.
- Result (numbers): **yes, it was out of money, and the entry below this one is wrong.** The
  bracket places the spendable balance between two adjacent reservations:
  `max_tokens` 4000 (reserving ~$0.00096) **accepted**, 5000 (~$0.0012) **refused**. OpenRouter's
  own affordability message is consistent and sharper -- "you requested up to 20000 tokens,
  but can only afford 5881", which at $0.24/M output is **$0.0014**. So the balance is about
  **a tenth of a cent**, not $10.96. The confirmation came by accident and is the cleanest
  part of the measurement: the owner raised the key's cap by $5, and `limit` went 20 -> 25
  and `limit_remaining` 10.95 -> 15.95 while `usage` stayed at 9.0502 and the affordability
  ceiling did not move at all.
- What it means / next step: **`limit` and `limit_remaining` are a spending cap on the key,
  not a balance.** The cap answers "how much is this key permitted to spend"; it is set by
  hand, costs nothing, and funds nothing. The account's purchased credit is a separate
  figure this key cannot read (`/api/v1/credits` returns 403 for a non-management key), which
  is why the wrong number was the only number visible. `usage: 9.05` was the tell in
  hindsight: it is approximately everything the account was ever funded with. The 402 body
  also names the real source, `limit_source: "openrouter_credits"`, and the key endpoint will
  cheerfully report `effective_budget.scope: "key_limit"` with $15.95 remaining while refusing
  a $0.0012 reservation -- which is itself proof the binding budget is not the key's.
- **Both effects were real at once, which is why this took three positions to get right.**
  With ~$0.007 available, 14b's uncapped reservation (~$0.004) fit and 235b's (~$0.07) did
  not, so "the cheap rungs run and the expensive one does not" looked like evidence that
  money was not the constraint. The reservation mechanism is real and `--max-tokens 2048`
  earns its place regardless; it was simply not what stopped rung 3 in the end.
- **Not an apparatus fault**: no code was wrong and no reported number was ever at risk. It
  is the same class as 2026-12-02's, a wrong diagnosis of mine in prose rather than in
  Python, and it is the second time in three days that reading a vendor's own field without
  testing what it meant produced a confident wrong answer. Caught both times because the
  owner checked the number and pushed back rather than accepting it.
- **Rung 3 is abandoned**, not pending: the credit balance ran out and was not renewed
  inside the milestone. It finished V1-full and never started V3, and the ladder's row is
  V3 minus V1-full, so it contributes **no row at all**, not even a weak one. $0.41 is sunk.
  `eval/hosted_report.py` now says this where the rung's row would have been, reading the
  session count and the spend off the partial file rather than quoting them (D53). D63 moves
  to **Agreed** with a fourth caveat: three Qwen points order a trend without establishing
  one. Total cloud spend **$9.05 of the 100 USD cap**, and the ladder is finished.
- `eval/figures.py` gains `h7-scaling.png`, the curve as a dot-and-interval plot on an ordinal
  axis. Ordinal, not a size axis: the frontier arm publishes no parameter count and a
  mixture-of-experts rung's total parameters are not comparable with a dense rung's anyway, so
  even spacing with the family boundary drawn in is honest where a size axis would invent
  precision. Its points come from `hosted_report`'s own functions rather than a second copy of
  the arithmetic, so the figure and the table cannot drift apart. 553 tests pass.

## 2026-12-02: the ladder draws the curve, and the rung that stopped was not out of money

*(Corrected 2026-12-04: the second half of this title is false, and so is this entry's
"Nothing was out of money and no credit purchase was needed". The account held about $0.001.
The reservation effect it describes is real and `--max-tokens` is kept on its own merits, but
it was not what stopped rung 3. Left standing rather than rewritten, with the measurement that
overturns it directly above, because M3's recorded lesson was a checklist that asserted a
superseded decision and the fix for that is a visible correction, not a clean record.)*

- Question: does the V1-versus-multi-agent gap move with model capability, and where?
- Setup (models, data, seed, commit): `eval/runs/hosted-qwen3-{14b,32b}.json` at `fb2a5db`,
  held out, 40 targets x 1 seed x V1-full/V2-full/V3, menu shipped, temperature 0,
  `reasoning: {enabled: false}`, provider pinned `deepinfra/fp8`, talker and shopper local so
  exactly one thing moves. Local baseline `eval/runs/heldout-*.json`, restricted to seed 17.
- Result (numbers): **best-turn constraint precision@5, V3 minus V1-full, is monotone in
  capability**: local `qwen3:8b` **-0.035** (9-12, p=0.6636), `qwen3-14b` **+0.005** (10-8,
  p=0.8145), `qwen3-32b` **+0.055** (16-8, p=0.1516), `claude-sonnet-5.5` **+0.125** (22-6,
  **p=0.0037**). The paired win counts rise in the same order. Only the Sonnet arm clears
  p < 0.05, so **the gate's verdict is unchanged**, but the sign flips between 8B and 14B and
  the magnitude grows at every step. Ladder spend **$0.61** for the two Qwen rungs, against
  $7.03 for the Sonnet point.
- What it means / next step: D62 could say only that a scale boundary **exists**; four points
  in order say roughly **where** it is, for about $0.20 of new spend. Recorded with three
  caveats built into `eval/hosted_report.py` rather than left to memory: **(a)** the 8B row is
  the *local* arm on Ollama and Metal, because the hosted `qwen3-8b` replication control the
  plan specified was never run, so the bottom point differs in serving stack as well as size
  and is a baseline rather than a rung; **(b)** on the 14b arm **V1-full and V2-full returned
  the identical page on 36 of 40 targets**, so that arm's V2 rows are near-vacuous -- M2's
  recorded fault returning, and the report now *detects* it rather than relying on a reader
  noticing an ordinary-looking tie; **(c)** n=40 at one seed throughout.
- Separately, the reasoning question from 2026-12-01 is **settled**: `reasoning_tokens` is
  **0 across all 2,822 calls** that carry the field. The 235b rung is not thinking. What it
  does instead is sharper: its **median call is normal** (37 tokens against the 32b rung's
  26), and **31 of 458 calls (6.8%) generate to the pinned endpoint's 16,384-token ceiling**
  and are cut off mid-answer. One tail explains the 4x mean tokens, the 2,398 s turn and why
  40 sessions cost 4x what 120 cost on 14b. A truncated call is billed, slow, and shaped like
  a result. Note the ceiling is the **endpoint's** `max_completion`, shared by all three rungs
  under `deepinfra/fp8`, so the pin is tight on tier as well as quantisation and the 14b and
  32b rungs simply never approached it (max 179 and 232).

## 2026-12-02: a request refused for its reservation, not for its cost

- Question: rung 3 died three passes running on HTTP 402 and the error's remedy hint said to
  add credits. Was the account actually out of money?
- Setup (models, data, seed, commit): `GET /api/v1/key`, then single live calls against
  `qwen/qwen3-235b-a22b-2507`, `qwen3-14b` and `qwen3-32b`, provider pinned `deepinfra/fp8`.
- Result (numbers): **no.** The key reports `limit 20`, `usage 9.0421`,
  **`limit_remaining 10.9579`**. One call to the 235b rung with **no `max_tokens` is refused**;
  the identical call with **`max_tokens=2048` succeeds for $0.000002**; at `12000` it is
  refused again; and **14b and 32b both succeed uncapped**. Endpoint metadata explains the
  asymmetry: `qwen3-235b-a22b-2507` advertises a **235,929-token** completion window against
  far smaller ones on the cheaper rungs.
- What it means / next step: **OpenRouter reserves credit against the worst-case completion
  before a call runs**, so an uncapped request on a model with a very large completion window
  is refused on the *reservation* while the same account funds the smaller rungs without
  trouble. Nothing was out of money and no credit purchase was needed. `--max-tokens` now
  exists and the ladder passes **2048**, which is 9x the largest completion either finished
  rung produced (232), so it would have been inert for them and truncates nothing legitimate
  on rung 3 while cutting the runaway calls short. **Not counted in the apparatus tally**: the
  code did the right thing by refusing to retry a 402. The fault was mine, in the advice --
  I read the error's remedy hint and recommended adding credits without testing it, which is
  the assumption-instead-of-verification this project exists to catch, in prose rather than in
  Python. Caught because the owner checked the number and asked.

## 2026-12-01 (evening): the retry knew HTTP's transient codes, not the provider's

- Question: with the bare `TimeoutError` caught and patience raised to 8 attempts, does the
  ladder now survive its provider?
- Setup (models, data, seed, commit): the ladder at `c609bee`, all three rungs, provider
  pinned `deepinfra/fp8`, held out x 1 seed x V1-full/V2-full/V3, `--reasoning off`,
  `--max-spend 2.00` per rung.
- Result (numbers): **no, and it failed the same way a third time.** Three more deaths, all on
  codes the retry refused to wait out: two **521** and four **522**. Each body carried the
  real failure under `metadata.previous_errors` -- a **429** or a **504**, both already in the
  transient set. The logs show 4 retries fired per rung and then a raise, so the retry had
  waited out the genuine failure and raised on the wrapper around the next one. Rung 1 reached
  **40 of 120** and kept them ($0.0251); rung 2 died at **0**; rung 3 ran unblocked to 10 of
  120 and was stopped deliberately (below).
- What it means / next step: **520 to 527 are Cloudflare's codes, not HTTP's.** Cloudflare
  fronts several OpenRouter providers, so they arrive routinely, and a standard transient set
  is not the same thing as a given provider's transient vocabulary. Fixed twice over so the
  fix does not rest on having guessed the range right either: the range joins the set, **and**
  `is_transient` reads the provider's own codes inside the body, so an unrecognised wrapper
  around a known failure is still waited out. A plain 400 is still not retried. **Apparatus
  fault 22**, counting the span loss below as part of the same incident, by the precedent set
  when a missing retry and a once-at-the-end run file were counted as one.
- Second defect, same incident: **spans were one write after the last session**, so every rung
  that died wrote an *empty* trace file and a resumed rung would have carried sessions with no
  record of the calls behind them. The morning's checkpoint saved the sessions and silently
  dropped their calls, which is D62's class one layer down. Spans now append as sessions
  finish, keyed on a high-water mark; verified on live work at 607 spans mid-rung. No reported
  number was ever at risk, since `hosted_report.py` and `figures.py` read run files, not spans
  -- what was at risk was the per-call latency, the input/output token split and the serving
  provider.

## 2026-12-01 (evening): the 235b rung is four times as verbose, or is reasoning, and a token total cannot say which

- Question: `qwen/qwen3-235b-a22b-2507` emits ~4x the output tokens of `qwen/qwen3-14b` on the
  same number of calls. Is it reasoning despite `--reasoning off`, or merely verbose?
- Setup (models, data, seed, commit): partial run files `hosted-qwen3-14b` (40 sessions) and
  `hosted-qwen3-235b` (10 sessions), held out, 1 seed, pinned `deepinfra/fp8`, `--reasoning
  off` which sends `reasoning: {"enabled": false}`.
- Result (numbers): per session, 14b 15.3 calls / **4,596 tokens**, 235b 15.8 calls /
  **18,360 tokens**. Turn latency p50 3.4 s against 5.2 s, but **mean 5.5 s against 60.8 s**
  and **max 54 s against 2,398 s**: the big rung has a tail two orders of magnitude out, and
  at ~492 s/session needs ~15 h for its 120. OpenRouter's free model listing
  (`/models/{id}/endpoints`) shows 14b and 32b list `reasoning` and `include_reasoning` among
  their supported parameters and **235b lists neither**, so the arm's `reasoning: {"enabled":
  false}` is **dropped for that rung** and the arm has been asserting a setting it never
  received.
- What it means / next step: probably benign -- `-2507` is the instruct variant, with no
  thinking mode to disable, which is likely why the parameter is absent -- and the token
  evidence agrees, since a reasoning 14b should emit *more* than a non-reasoning 235b, not 4x
  fewer. **But probably is not a measurement**, and the docs hold a trap that makes guessing
  expensive: `reasoning: {exclude: true}` does **not** stop a model reasoning, it hides the
  text and **still bills the tokens**, and reasoning is counted *inside* `completion_tokens`
  rather than beside it. A run can pay for thinking it believes it disabled and read no
  differently. `completion_tokens_details.reasoning_tokens` settles it and arrives on every
  call; it was being discarded, which is P1's class (data the provider sends, destroyed by the
  reporting). It now reaches the trace as `gen_ai.usage.reasoning_tokens`. **The reading is
  deliberately asymmetric**: a non-zero value is evidence a model reasoned, a zero is *not*
  evidence it did not, because a provider reporting no detail also reads as zero. Recorded as
  an open question the instrument can now answer, **not** counted in the fault tally, since
  nothing is yet shown to be wrong. Rung 3 was also moved behind the two cheap rungs, which
  need under an hour each, rather than blocking them for 15 hours; it keeps its 10 sessions
  and $0.0988 and resumes.

## 2026-12-01 (later): the retry had a hole exactly where the interruption was going to be

- Question: does the checkpoint-and-resume machinery built this morning actually survive a
  real interruption? The laptop was going to sleep mid-batch, which is the case it was built
  for.
- Setup (models, data, seed, commit): the ladder at `a6305e0`, rung 1 `qwen/qwen3-14b` and
  rung 2 `qwen/qwen3-32b`, provider pinned `deepinfra/fp8`, held-out x 1 seed x
  V1-full/V2-full/V3. Lid closed ~15:30, machine asleep until ~16:09.
- Result (numbers): **resume worked and the retry did not.** Rung 1 resumed cleanly at 15:08,
  carrying 15 sessions and their $0.0096 against the $2.00 ceiling, then died at **30 of 120**
  at 15:28 on a DeepInfra **521 whose metadata carried a preceding 429**, its five retries
  exhausted: the pool rate-limits for longer than ~2 minutes of patience. Its 30 sessions were
  kept. Rung 2 started 15:28, slept with the machine, and died on wake at 16:11 with a bare
  **`TimeoutError: The read operation timed out`**, uncaught, having completed **nothing**.
- What it means / next step: **the retry missed the one failure the interruption was certain
  to produce.** `urlopen` wraps most failures in `URLError`, but a timeout on the *read* is
  raised as the builtin `TimeoutError`, which is an `OSError` and **not** a `URLError`, so it
  passed both `except` clauses. Caught now along with the rest of `OSError`, which is also how
  a connection reset arrives when the network changes under a call -- relevant here, since the
  machine moved between two networks. Patience raised from 5 attempts over ~2 min to 8 over
  ~8.6 min, each wait capped at 120 s so the patience is spread across attempts that can
  notice a recovery rather than spent on one sleep that cannot. **The provider pin stays**:
  `deepinfra/fp8` is the only upstream serving all three rungs, so allowing fallbacks would
  vary the serving stack between rungs, which is precisely what the pin exists to prevent
  (P3). The runner instead retries itself across up to 8 passes, resuming each unfinished rung
  from its partial, which is cheap only because resume made repeated attempts cumulative.
  **The morning's work is what made the afternoon's failure survivable**: rung 1 kept 30
  sessions where it would previously have kept none. **Two notes worth keeping.** A guessed
  constant (five retries, two minutes) is an assumption, and this one was wrong within hours
  of being written. And an exception hierarchy is not a guess you get to make: `TimeoutError`
  not being a `URLError` is the kind of fact that has to be checked, not assumed, which is the
  same rule this project already applies to model names and prices.

## 2026-12-01: a hosted batch with no retry and no partial write loses everything it paid for

- Question: not a question that was asked. The Qwen3 ladder was launched to locate the
  scale boundary D62 showed exists, and instead it found the twentieth apparatus fault.
- Setup (models, data, seed, commit): `experiments` none; this is the harness itself at
  `1be1018`. Three rungs, `qwen/qwen3-14b`, `qwen/qwen3-32b` and
  `qwen/qwen3-235b-a22b-2507`, each held-out x 1 seed x V1-full/V2-full/V3 = 120 sessions,
  provider pinned to `deepinfra/fp8`, temperature 0 and reasoning off on every rung (the
  configuration the Sonnet arm could match on neither axis).
- Result (numbers): **both completed rungs died, neither left anything behind.**
  Rung 1 at **95 of 120 sessions** after 80 minutes, on
  `{"message": "Provider timed out after 300354ms", "code": 504}` arriving **inside a 200
  response**. Rung 2 at **105 of 120 sessions** after 104 minutes, on an HTTP 429 reading
  `"limit_source": "upstream_provider_shared_pool"`. Neither failure is about this project:
  both are a shared upstream being busy. **Total loss: 200 of 240 paid-for sessions and
  about 3 hours of wall clock, for $0.11.** The money is trivial, the wall clock is not.
- What it means / next step: **two apparatus defects in one incident, counted as one fault.**
  First, `OpenRouterBackend` had no retry, so a single blip was fatal to a batch; it now
  backs off exponentially with jitter over five attempts on 429, 5xx and timeouts only, and
  reads the retryable code from inside the body as well as the HTTP status, because rung 1's
  504 came back on a 200. Second, the harness wrote its run file once, after the last
  session, so any failure discarded the whole arm; it now checkpoints every five sessions to
  a `*.partial.json` sidecar, deleted only once the real run file is on disk. Verified by
  killing a run mid-flight: five sessions survived. A retry can only turn an aborted run
  into a completed one, never change what a successful call returned, so the arms stay
  comparable; all three rungs re-run on the identical code regardless. **`retries_used` is
  counted and the policy recorded per arm, because a retried call waited through its backoff
  and its `latency_s` is no longer a clean reading of the model** -- the same discipline as
  D24, record the miss rather than retune until it disappears. A third, cosmetic defect rode
  along: the runner redirected a block-buffered stdout, so rung 3's log was empty for 48
  minutes and its progress was unobservable. **Running total: twenty apparatus faults against
  one genuine product bug.** The pattern holds that the measurement, not the system, is where
  this project loses its time: the thing being measured never failed here at all.

## 2026-11-30: the negative result does not survive a frontier model, and it costs 6x

- Question: every number in this study is a number about `qwen3:8b` on one laptop, and the
  obvious objection to D57 is that the literature's positive multi-agent claims are made with
  much larger models. "Multi-agent does not help" and "multi-agent does not help an 8B model"
  are different papers. The criterion was fixed in writing before the run, in D40's spirit:
  **if any multi-agent variant beats V1-full at p < 0.05 under tool parity on an arm above
  `qwen3:8b`, D57's verdict is model-specific and must be restated as such.**
- Setup (models, data, seed, commit): `eval/runs/hosted-sonnet-5-5.json`. Held-out split,
  40 targets x 1 seed (17) x V1-full, V2-full, V3 = 120 sessions, 939 turns. Tool parity
  (D42) and the shipped menu throughout, so the menu is the same object D56 studied. Thinker
  `anthropic/claude-sonnet-5.5` through OpenRouter, **provider pinned to `claude-on-aws`**
  and the pin verified in the run file (2,957 of 2,957 hosted calls served by
  `Claude Platform on AWS`). **Talker and shopper both stayed local and unchanged**
  (`qwen3:1.7b`, `llama3.2-vision:11b`), so exactly one thing moved against the local arm.
  113 minutes, exit 0, **$7.0304 of a $12 ceiling enforced at the router**. Two configuration
  misses, recorded rather than retuned: the endpoint **rejects `temperature`** and **refuses
  to disable reasoning** (`400: Reasoning is mandatory for this endpoint`), so it ran at
  `effort: low` against the local arm's `temperature=0` and thinking off.
- Result (numbers): **the gate is passed, on one metric of three.** V3 minus V1-full, paired
  on (target, seed), `eval/hosted_report.py`:

  | metric | V2-full | V3 |
  |---|---|---|
  | satisfied@1 | -0.100, 0-4, p=0.1250 | +0.125 [+0.000, +0.250], 6-1, p=0.1250 |
  | satisfied@5 | +0.000, 2-2, p=1.0000 | +0.075 [-0.050, +0.200], 5-2, p=0.4531 |
  | constraint precision@5 | +0.005, 10-7, p=0.6291 | **+0.125 [+0.050, +0.200], 22-6, p=0.0037** |

  The precision result **survives Bonferroni over the gate's own six tests** (0.0222) and is
  **positive in all three bands** (easy +0.169 7-1, medium +0.129 9-3, hard +0.077 6-2), so
  it is not one band carrying it. **The same comparison, same 40 targets, same seed, same
  menu, run locally gives V3 -0.035 (9-12, p=0.6636): the sign flips with the model and
  nothing else.** V2-full separates on nothing, in either arm.
  **What it costs:** V3 spent **$5.6112 of the $7.0304** ($0.1403 a session against V1-full's
  $0.0230), at **7.45 model calls a turn** against V1-full's exactly 2.00, and **13,767 ms a
  turn against 2,808**. Measured from the trace spans, not apportioned. **The mechanism is the
  critic loop**: `v3_retrieval` runs 2.65 times a turn, each retry forced by `v3_critic`. The
  identical loop ran locally and bought nothing, so what changed is the quality of the retry.
  **The D49/D56 rider, answered both ways.** Capability does move tool choice unaided: hosted
  V1-full takes `search_relevance` to **57.1% of refinements (8 of 14)** from local's 15.4%
  (6 of 39), menu untouched and nothing reworded. **But V3 still picks it 0 of 238
  refinements, exactly as local's 0 of 248.** A tool named in the prompt beats a tool moved up
  the menu (D56) and beats a better model too. Separately, V1-full **refines much less often**
  hosted, 14 of 318 turns (4.4%) against 39 of 294 (13.3%), while choosing better when it does.
  **An apparatus check that passed:** the recorded spend reconciles **exactly** to the
  published $2/$10 per million over 1,307,814 input and 441,478 output tokens, so P2's cost
  accounting is right and OpenRouter took no markup.
  **An apparatus fault that did not:** traces were written to `traces-{split}.jsonl`, keyed by
  split alone, so **every run on a split deleted the previous run's spans without saying so**.
  The held-out batch ran one variant per invocation, so five variants' traces were destroyed
  in turn and this arm overwrote the survivor. No published number ever came from the trace
  file, which is the only reason it cost nothing. Fixed: `trace_path_for` names the file after
  the run file (`eval/run_harness.py`), with a test. **Nineteenth apparatus fault against one
  product bug.**
- What it means / next step: **D57 is restated as model-specific (D62), not withdrawn.** Its
  measurement stands for `qwen3:8b`; the sentence it licensed does not generalise. Three
  things keep the claim honest and all three belong in the report: it is **one metric of
  three**, it is **one seed at n=40** on an endpoint that **cannot be made deterministic**, and
  it costs **6.1x the money and 4.9x the wait**. The plan called for a scaling curve and this
  is one point, which is the thing a curve exists to avoid: the next arm, in a different family
  or at a different size, either reproduces the reversal or does not. Three seeds here is ~$21,
  inside the 100 USD cap, and is the owner's call. **Spend to date: $8.16 of 100 USD**, the
  project's first non-zero spend ($1.13 on smokes that found four defects, $7.03 on the arm).

## 2026-11-30: the shopper is not a vision model, and D34 blamed the model for the prompt

- Question: the owner objected that `llama3.2-vision:11b` as the simulated shopper invites a
  reader to ask why a vision model does a language-only task. The objection is correct on the
  fact: `LLMShopper.react` sends a text-only prompt and `OllamaBackend` has no image path, so
  the vision tower is never invoked. Two text-only replacements had been tested and rejected
  (D32 `llama3.2:3b`, D34 `mistral:7b`), **but neither comparison controlled for size**, and
  D32's own revisit condition named the missing arm and nobody ran it.
- Setup (models, data, seed, commit): `experiments/shopper_candidates.py`, 20 dev targets
  per arm, V0 as the assistant so no agent model call confounds the shopper's, seed 17,
  `qwen3:8b` uninvolved. Five arms, 482 turns, all local, zero spend. Bar fixed in the
  docstring before the run: asks for a closure the hidden target does not have on <= 5% of
  turns. Transcripts saved to `eval/runs/shopper-probe.json` **before anything is scored**,
  and every number below is `--rescore` reading that file, not the console output of the run.
- Result (numbers):

  | arm | as registered | common closures only | s/turn | flagged |
  |---|---|---|---|---|
  | `llama3.2-vision:11b` (incumbent) | 7/110 (6.4%) | **3/110 (2.7%)** | 1.4 | Adjustable x4, Buckle x2, Elastic Gore x1 |
  | `llama3.1:8b` | **1/136 (0.7%)** | **1/136 (0.7%)** | 1.1 | Buckle x1 |
  | `mistral:7b` as shipped | 17/70 (24.3%) | 17/70 (24.3%) | 1.4 | **Zipper x15**, Lace up x2 |
  | `mistral:7b` neutral example | **1/91 (1.1%)** | 1/91 (1.1%) | 1.4 | Lace up x1 |
  | `mistral:7b` constraint line | 7/75 (9.3%) | 7/75 (9.3%) | 1.4 | **Zipper x7** |

  - **The incumbent is clean, and D34's 2.1% reproduces.** Four of its seven flags are
    `Adjustable`, a closure held by **one item in 50,066**: "a strap I can adjust" describes a
    property, it does not request that item. Excluding closure values under 50 items gives
    **2.7%** against D34's recorded **2.1%**. The floor was chosen after the run and is
    declared as such; it sits in a real gap in the distribution (T-Strap 28, then Snap 70) and
    both columns are printed so a reader can disagree and still have the number.
  - **The zipper was in the prompt, not the model.** **15 of `mistral:7b`'s 17 flags are
    Zipper**, and `REACT_PROMPT`'s worked example is
    `{"done": "no", "say": "something I can zip up"}`. Replacing that example with a
    content-free placeholder, nothing else changed, takes it **24.3% to 1.1%**, Fisher exact
    two-sided **p=0.0000024**.
  - **D34's own hypothesis is the weaker one.** Its constraint line ("do not ask for a feature
    that is not on that list") reaches only **9.3%**, is separated from the example fix
    (**p=0.0234**), and **all 7 survivors are still Zipper**. It suppresses the symptom
    without removing the cause. The incumbent never copies the example at all, which is why
    this hid for a week: the defect only bites a model small enough to copy the example's
    content instead of its form.
  - **The size-matched candidate clears the bar and is not separated from the incumbent.**
    `llama3.1:8b` is text-only, 4.9 GB against 7.8, 1.1 s/turn against 1.4, and drifts on
    1 of 136 turns. Against the incumbent's cleaned 2.7%, **p=0.327**: the honest claim is
    *no worse*, not *better*. It also named a brand once in 136 turns ("a pair of canvas
    Converse"), which is D32's failure mode appearing as a rare lapse rather than a
    systematic one. The incumbent named none.
- What it means / next step: **the kept-on-size story is retired and the write-up changes.**
  The incumbent won D32 and D34 on parameters, not on modality, and a text-only equal exists;
  the reason to keep it is now that nothing separates them while switching costs ~8 h of
  re-runs and would leave M1 to M3 on a different instrument from M4. The owner kept it on
  those grounds (D61), so **no published number moves**. `technical-report.md` section 3.1
  now says the vision weights are never invoked and why the model was chosen anyway, and
  section 7 carries the probe. **The prompt example is left as shipped**: fixing it would
  change the measuring instrument mid-study for a defect the incumbent demonstrably does not
  have, and it is recorded with a revisit condition instead.
  **Apparatus faults now eighteen against one genuine product bug** -- this one belongs to
  the measurement twice over, since the probe's own first detector scored all five slots and
  reported the incumbent at 44.1% against its own recorded 2.1%, caught only because the
  control arm existed to reproduce D34 and visibly did not.

## 2026-11-28: the router's hidden cost, found by drawing the charts

- Question: M4's analysis items. Tables and charts for H1 to H6, and the technical report's
  first draft. Nothing here was meant to be a new result.
- Setup (models, data, seed, commit): `eval/figures.py` (matplotlib 3.11.2, added as a dev
  dependency), one figure per hypothesis into `docs/report/figures/`, every value read from
  `eval/runs/*.json` at render time. `eval/failure_labels.py` re-run over the five held-out
  runs, 600 sessions and 4,382 turns.
- Result (numbers):
  - **The false-claim detector had been excluding V4 by a name prefix.** FM-2.6 applied to
    `("V0", "V1")` and V4 matches neither, so its rate printed as `n/a` through M3 and M4.
    V4 owns no talker: every turn is delegated to V0 or V1, **both of which describe
    results**. Measured, held out: **V0 12.2%, V1 4.4%, V4 8.6%** of turns carry a false
    attribute claim.
  - **It is a finding, not a correction.** V4's rate is a mixture of its branches: it routes
    **42.1%** of turns to V0 and 57.9% to V1, predicting **7.7%** against **8.6%** measured.
    So V4 holds V1's accuracy at 65% of its latency **while roughly doubling V1's rate of
    false statements**, because half its turns run V0's reply path. D54 understated V4's cost
    in a dimension it never looked at. D60.
  - **The data had contradicted the label all along**: the same report prints V4 restating the
    request on 0.4% of turns, beside V0's 0.0% and V1's 0.9%, against V2's 16.2% and V3's
    16.1%. V4 was grouped with the talker variants while behaving nothing like them.
  - **Step repetition replicates**: V0 returns a byte-identical page on **56.6%** of held-out
    turns against the dev split's 55.5%, which is the failure V4's classifier predicts. V3 is
    lowest at 2.7% against V1's 8.5%, still the one mode where the specialist team leads.
  - **Two figure claims were wrong before they were checked, both mine.** A subtitle asserted
    V1-full's hard band as 0.513; it is **0.436**, and V3 is nominally *ahead* on hard
    (0.462, +0.026, 5-4, p=1.0000), which is H4's predicted shape. And H5's rates were
    typed into the script rather than read, so the figure now calls the labeller. Both are
    the D53 class: a number correct nowhere, typed from memory beside numbers that were read.
  - **The apparatus tally does not reconcile.** CLAUDE.md records "twelve against one" at
    M3's close, but M2 contributed ten apparatus faults plus D44 (the product one) and M3
    added five, which is **fifteen**. With D59 and D60 the count is **seventeen against one**.
    Corrected in place.
- What it means / next step: drawing a chart is a different act from reading a table, and it
  caught three things the tables did not: an excluded variant, an invented number and a
  tally that did not add up. The report's section 6 is on the apparatus, and it had to
  flag its own count mid-draft. **The charts and tables now both regenerate from the run
  files**, which is D53's standing revisit condition, so the citation-error class is closed
  structurally rather than by vigilance.

## 2026-11-28: D40's gate fails again with the ceiling gone, and that discharges the caveat

- Question: M2's gate failed with a caveat attached to it, *not measurable here*, because
  `satisfied@5` sat at 1.000 on two of three dev bands. Does a multi-agent variant beat the
  single agent when the metric has room to show it?
- Setup (models, data, seed, commit): `eval/run_harness.py --split held_out --seeds 3 --menu
  shipped`, 40 held-out targets x 3 seeds = **120 sessions per variant**, six variants, **zero
  overlap with the 20 dev targets**, bands 13 easy / 14 medium / 13 hard. `qwen3:8b` thinking,
  `llama3.2-vision:11b` shopping, V3's talker `qwen3:1.7b`. Six separate invocations, one per
  variant, because the harness writes its file at the end of a run and a single combined
  invocation that dies at hour seven loses everything. **8h05m wall clock on Metal, every exit
  0, zero cloud spend.** Reported by `eval/heldout_report.py`. The gate is as fixed in writing
  in D40: a multi-agent variant must beat V1 at p < 0.05, under tool parity (D42), so the arms
  are V1-full, V2-full and V3 holding the same menu.
- Result (numbers):
  - **The ceiling is gone, and it was a sampling artefact as much as a metric one.**
    `satisfied@5` lands at **0.592 to 0.817** across variants against dev's 0.933 to 0.967,
    with no band pinned. The band proportions are near identical (dev 35/30/35, held out
    32.5/35/32.5), so this is not a difficulty-mix effect: **the 20 dev targets were an
    optimistic draw within their own bands.**

    | variant | satisfied@1 | satisfied@5 | precision@5 | calls | mean turn |
    |---|---|---|---|---|---|
    | V0 | 0.333 [0.250, 0.417] | 0.592 [0.508, 0.675] | 0.312 | 0.0 | 26.5 ms |
    | V1 | 0.592 [0.500, 0.683] | 0.783 [0.708, 0.850] | 0.488 | 14.9 | 2,788 ms |
    | V4 | 0.592 [0.500, 0.675] | 0.767 [0.692, 0.842] | 0.492 | n/a | 1,801 ms |
    | V1-full | 0.592 [0.500, 0.675] | 0.800 [0.725, 0.867] | 0.488 | 14.7 | 3,127 ms |
    | V2-full | 0.625 [0.533, 0.708] | 0.817 [0.742, 0.883] | 0.502 | 15.3 | 1,812 ms |
    | V3 | 0.558 [0.467, 0.642] | 0.783 [0.708, 0.858] | 0.447 | 38.9 | 10,152 ms |

  - **D40's gate fails again, and this time without the caveat.** Against V1-full, paired on
    (target, seed), n=120: V2-full is **+0.033 (6-2, p=0.2891)** at k=1, **+0.017 (2-0,
    p=0.5000)** at k=5 and **+0.013 [-0.003, +0.032] (10-4, p=0.1796)** on precision; V3 is
    **-0.033 (14-18, p=0.5966)**, **-0.017 (5-7, p=0.7744)** and **-0.042 [-0.085, -0.000]
    (27-39, p=0.1753)**. **Nothing reaches p < 0.05 in either direction.** V2-full is
    nominally ahead on all three and never separates; V3 is nominally behind on all three.
  - **V1 over V0 replicates and grows.** satisfied@1 **+0.258 [+0.183, +0.342], 33-2**;
    satisfied@5 **+0.192 [+0.117, +0.275], 26-3**; precision **+0.177 [+0.127, +0.227],
    59-11**. All three separated, all p < 0.0001.
  - **H6 holds at scale.** V4 ties V1 on all three (**+0.000** 14-14, **-0.017** 5-7,
    **+0.003** 28-28) while beating V0 by the margin V1 does (+0.258, 31-0; +0.175, 22-1;
    +0.180, 54-3), at **1,801 ms against 2,788 ms**.
  - **D43(a) does not replicate.** It recorded the four-tool V1 as scoring *worse* than the
    two-tool one (0.900 against 0.967, 0-4 paired, p=0.125 on dev). Held out, V1-full minus V1
    is **+0.000 (6-6)**, **+0.017 (3-1, p=0.6250)** and **-0.000 (15-17, p=0.8601)**. The extra
    tools are **neutral, not harmful**.
  - **V3's cost case is now overwhelming**: 38.9 calls and 10,152 ms per turn, 3.6x V1's turn
    latency, for nominally the worst accuracy of the three parity arms.
- What it means / next step: **the strongest negative result in the project, and the one it
  was built to produce.** M2 could say only *no variant beats V1, and the dev split could not
  have shown it if one did*. Held out, on six times the targets with the metric off its
  ceiling, the answer is the same and the hedge is gone. D43 stands, D54 stands, and the
  literature's prediction written down before building holds on the harder test. Two
  corrections follow: D43(a)'s **conclusion** survives (two tools, not four, since the extra
  two cost 339 ms a turn for nothing) but its **stated reason** does not, which is the D53
  pattern again of a decision being right for a reason that was not. And V4's `model_calls`
  read 0 in every run file ever written, because the harness fills cost from
  `architecture.router` and V4 owns no router; D54's published 7.7 calls came from spans in
  the log, so the figure was right and the file was wrong. Fixed, with tests.

## 2026-11-27: the better tool distribution does not score better, and on V3 the reorder never landed

- Question: D49's open limit. The probe showed the tool distribution *can* be moved by
  presentation alone. Nothing showed the moved distribution *scores* better, and D49 stayed
  Proposed on exactly that. A session run decides it.
- Setup (models, data, seed, commit): `eval/run_harness.py --variants V1-full,V3 --shopper llm
  --agent-backend ollama --split dev --seeds 3 --menu {shipped,relevance-first}`, 120 sessions
  per arm, 20 dev targets x seeds 17/18/19, `qwen3:8b` thinking, `llama3.2-vision:11b`
  shopping, V3's talker `qwen3:1.7b`. 4h23m wall clock on Metal, zero cloud spend. Arms differ
  by the **order of the tool menu and nothing else**: `search_relevance` moves from fifth to
  third, no words changed. Arm D of the probe (the prompt nudge) is deliberately absent: it
  sends 36 of 45 refinements to the ~485x-cost tool (D41), which would confound a better
  choice with a more expensive one. Scored with `best_turn_precision` (D52), paired on
  (target, seed), 2000-resample bootstrap, seed 17. Runs at `eval/runs/d49-shipped.json` and
  `eval/runs/d49-relevance-first.json`.
- Result (numbers):
  - **The control reproduces D48 exactly, on an independent run three weeks later.** V1-full
    picks `search_relevance` on **8 of 430** turns and V3 on **0 of 431**, which are D48's two
    numbers and D48's two turn counts. The `--menu shipped` path is behaviourally identical to
    what shipped, so any arm-B difference has one possible cause.
  - **Arm B moves V1-full as the probe predicted.** `search_relevance` goes from 8 picks to
    **40**, and from 22.2% to **58.0%** of refinements (probe: 20.0% to 66.7%). Refinements
    overall nearly double, 36 to 69.
  - **It buys nothing.** V1-full, relevance-first minus shipped, paired n=60: satisfied@1
    **-0.067** [-0.150, +0.000] 1-5; satisfied@5 **+0.017** [-0.033, +0.083] 2-1; constraint
    precision@5 **-0.020** [-0.060, +0.020] 10-13. **Nothing separates**, and the point
    estimate on two of the three is negative. Cost is flat: 14.3 to 14.7 calls/session, 3,229.6
    to 3,067.2 ms mean turn.
  - **On V3 the reorder never landed, and the reason is in V3's own prompt.** V3 picks
    `search_relevance` **0 of 374 refinements** with it sitting third, exactly as it did with it
    sitting fifth. The menu renders correctly and V3 consumes it: `RETRIEVAL_PROMPT` names
    `search_composed` and `search_rewritten` in its guidance line and uses `search_composed`
    again in its JSON example, while `search_relevance` appears nowhere outside the rendered
    menu. **A tool named in the prompt beats a tool moved up the menu.**
  - **The reorder still changed V3, sideways, and it cost something.** `search_rewritten`
    collapses 79 to **6** and `search_composed` rises 281 to **368**. V3 constraint precision@5
    **-0.040 [-0.073, -0.010], 5-15 paired, separated**, with 40 of 60 sessions tied. Treat it
    as suggestive, not settled: it is one separation in six comparisons, near the rate chance
    alone would give.
- What it means / next step: **D49's answer is no, and the menu does not change.** The criterion
  was fixed in writing before the run and it is not met. Two things are worth carrying. First,
  the probe was faithful about the distribution and silent about the score, which is exactly the
  limit D49 recorded about itself, so the pre-registered caution paid: applying the reorder on
  the probe alone would have shipped a change that is neutral at best and, on V3, measurably
  harmful. Second, **D48's zero has two different causes, not one.** For V1 it was position,
  and position fixes it. For V3 it is a prompt that names the competitors, which no amount of
  reordering reaches. D49's own revisit line flagged V3's 281 `search_composed` picks as
  unexplained by the probe; this explains them.

## 2026-11-27: the VLM gate passes, and it was wrong three times first

- Question: which small VLM captions the catalogue, and is a caption index worth building at
  all? The second half can kill the item, which is why it was run before anything was built.
- Setup (models, data, seed, commit): `experiments/vlm_caption_choice.py`, 60 catalogue images,
  `minicpm-v:latest` (5.5 GB) and `llava-phi3:latest` (2.9 GB), both already on disk so nothing
  was downloaded. `llama3.2-vision:11b` deliberately excluded: it plays the simulated shopper
  (D28), and a caption index written by the model that later shops against it is a
  contamination nobody could unpick. Bars fixed in the docstring before the first run: 6
  s/image, 20% invention, 50% grounding floor. Numbers from the commit that adds this entry.
- Result (numbers):
  - **Final verdict: `minicpm-v` clears every bar.** p50 **1.08 s/image**, so 5k captions in
    **1.5 h** rather than the 5.6 h the plan assumed; **56% grounded** against the 50% floor;
    **7% invention** against the 20% bar. `llava-phi3` also clears at 1.29 s, 50% and 10%.
  - **The verdict moved four times, and three of those were the instrument.**

    | run | verdict | stated reason | what was actually wrong |
    |---|---|---|---|
    | 1 (n=20) | drop | grounding 22% | substring matching |
    | 2 (n=20) | pass | invention exactly 20% | sample cannot resolve the bar |
    | 3 (n=60) | drop | invention 23% and 25% | catalogue treated as exhaustive |
    | 4 (n=60) | **pass** | grounded 56%, invents 7% | |

  - **Fault 1, grounding, 22% to 60%.** The scorer compared raw substrings. The catalogue
    writes `Boots`, `Knee High`, `Pull-on`; captions write "boot", "knee-high", "pull tab". So
    *"A beige knee-high leather boot with a pull tab closure"*, which names all four attributes
    correctly, scored **25%**, and run 1 concluded *the captions are not describing these
    shoes*. That reason is false; they describe them at 56%. **Same class as the contraction
    bug (D21)** and the same tell: both candidates failed identically, within one point.
  - **Fault 2, the prompt asked for different things than the scorer checked.** It requested
    colour and the heel, neither scored, and never requested how high the shoe sits, which is
    `sub_category` and a quarter of the score. Models were penalised for omitting a fact the
    prompt told them not to state.
  - **Fault 3, invention assumed the catalogue lists every true attribute.** It does not:
    `closure` is multi-valued on **140 of 158** distinct strings, and "Ankle Strap" sits beside
    "Buckle" on **1,106 of the 1,428** items that carry it. Of 30 flagged events, **17 were
    `closure`=ankle strap and 3 were `material`=patent leather, all compatible with the
    recorded value**; only 10 were contradictions. Exclusivity is now computed from
    co-occurrence in the catalogue rather than asserted: "knee high" and "ankle" co-occur **0**
    times, so that one stands.
  - **The excluded false positives are the best argument for the feature.** Those 20 captions
    named attributes that are true of the shoe and **missing from its catalogue row**, which is
    exactly the describable detail enrichment was proposed to capture. The detector was
    reporting the feature working as evidence it was broken.
  - **The one surviving failure mode is narrow and clean**: every remaining invention is
    `sub_category`, all 10 of them "knee high", as in "Type: Loafer Height: Knee-high". A shoe
    has one height, the catalogue records it, and these models guess it.
  - **The bars never moved.** 6 s, 20% and 50% are exactly as written before run 1. Eleven
    tests now pin the scorer in both directions, including one asserting a caption that says
    "suede" where the catalogue says `Leather` still scores 0.75 and one that keeps the old
    invention behaviour visible.
- What it means / next step: the gate passed and **the owner deferred the build anyway**
  (D55), on D49's ground: the measured bottleneck is tool *selection*, not retrieval, so a
  second index improves something that is not currently losing. Nothing in the enrichment
  pipeline is built. Two things to carry. **A gate that flips between n=20 and n=60 was never
  decided at n=20**: run 2 passed with invention at exactly 20.0% against a "more than 20%"
  bar, one caption from failing. And the running score stands at **twelve apparatus faults
  against one product bug**, with this experiment contributing three of its own before it could
  report anything.

## 2026-11-27: D24 replicates on recorded audio, and the M3 checklist item was already stale

- Question: M3 carried a stretch item to "confirm D21's STT checkpoint on recorded audio".
  Does it hold?
- Setup (models, data, seed, commit): `experiments/whisper_model_choice.py --audio recorded`,
  nine configurations over the 43 takes in `data/recordings`, covering 179 of 179 spoken
  turns. Bars as agreed: p95 <= 1000 ms, exact >= 0.95, no catastrophic transcripts.
- Result (numbers):
  - **The item was stale before M3 opened, and three places in `CLAUDE.md` still asserted
    it.** Recorded audio overturned D21 on 2026-11-20 in favour of D23; D23 fell the same
    day because its measurement had VAD off, which changes transcripts rather than only
    trimming silence; **D24 has been Agreed since 2026-11-23**. Nothing needed confirming.
  - **As an independent replication it is clean.** `medium.en`/mps/float16/beam5/vad-on
    gives turn-weighted **0.888** and slot agreement **0.888** at p50 519.0 ms and p95
    561.3 ms, against the **0.888** D24 recorded. Latency sits well inside the 1,000 ms
    budget.
  - **The agreed exact-match bar is still met by nothing**: best exact is 0.767, and the
    experiment prints "No configuration met both bars" and exits non-zero rather than
    quietly promoting the kinder slot metric. That is the D15 guard firing as designed.
  - The residual errors remain near-misses against a closed vocabulary, which is what the
    2026-11-20 entry predicted: "in patent leather" to "In-pitted leather", "in faux
    leather" to "in fox leather", "firstwalker" to "first walker". The one that still
    worries me is a **flipped** slot rather than a dropped one: "knee high for women" heard
    as "knee high for men", 4 occurrences, which produces a confident well-formed query over
    the wrong half of the catalogue and is undetectable downstream.
- What it means / next step: no decision changes and no re-run is owed. Two things worth
  keeping. **A checklist can rot while the decisions log stays right**: the log had D24
  Agreed for four days while `CLAUDE.md` told three separate readers that D21 was still
  proposed, and only running the experiment surfaced the contradiction. This is the same
  shape as D53, where a figure was right at its source and wrong where it was quoted. And
  **an experiment that exits non-zero is not necessarily a failure**: this one is reporting
  a bar it was built to refuse to move, which is the behaviour D15's mistake paid for.

## 2026-11-27: V4 routes half the turns to V0 and keeps V1's accuracy, the project's first architecture win

- Question: H6. Does a router over V0 and V1 buy V1's accuracy at less than V1's cost? D43
  made this the only version of V4 with a measured premise, since D40's gate had just
  failed and a router whose expensive branch is not better can only lose.
- Setup (models, data, seed, commit): `eval/runs/v4-dev.json`, 60 sessions and 438 turns
  over the 20 dev targets at seeds 17, 18 and 19. V1 branch thinks with `qwen3:8b` (D26),
  shopper is `llama3.2-vision:11b` (D8, D28), `--agent-backend ollama`. Spans in
  `eval/runs/traces-dev.jsonl`, 2,517 of them. Compared against V0 and the **shipped**
  V1 from `eval/runs/pilot-dev-negation-fixed.json`, paired on (target, seed), 60 of 60
  overlapping for both. Numbers from the commit that adds this entry.
- Result (numbers):
  - **The classifier splits the traffic nearly evenly: 47.3% to V0 (207 turns), 52.7% to
    V1 (231).** The reasons divide as the design predicted: all 207 V0 routes are "parse
    adds a constraint"; the V1 routes are 138 (31.5%) "parse restates what is already
    standing" and 93 (21.2%) "nothing in the vocabulary matched".
  - **The classifier is free.** `router.decide` costs p50 0.0013 ms, max 0.0531 ms, and
    **0.92 ms in total across all 438 turns**. D51 recorded this as 0.0 ms, which was
    true at the resolution then available and is now measured properly.
  - **V4 ties V1 on accuracy, at every k and on both metrics.** satisfied@1 0.750 against
    0.733 (8-7 paired, p=1.0000), @5 0.950 against 0.967 (1-2, p=1.0000), @10 0.967
    against 0.967 (1-1, p=1.0000). Best-turn constraint precision@5 (D52) 0.597 against
    0.603, **-0.007 [-0.073, +0.060], 18-20 paired, not separated**.
  - **V4 beats V0 decisively.** satisfied@1 0.750 against 0.467, **20-3 paired,
    p=0.0005**; @5 0.950 against 0.833, 7-0, p=0.0156; @10 0.967 against 0.883, 5-0,
    p=0.0625. Constraint precision@5 **+0.160 [+0.107, +0.217], 31-2 paired, separated**.
  - **It costs about half of V1.** 7.7 model calls per session against 14.0 (45% fewer)
    and 2,145 tokens against 3,695 (42% fewer). Mean turn to results 1,618.7 ms against
    3,030.1 ms (47% less); summed over the split, 709.0 s against 1,275.7 s (44% less).
    V4's own session rows report `model_calls` 0, because the router aggregates nothing
    from its branches; the 462 calls were counted from the spans instead.
  - **The median understates the saving and the mean is the honest figure.** V4's median
    turn is 2,454.1 ms against V1's 3,021.5 ms, only 19% better, because 52.7% of turns
    land in the V1 branch and the median therefore sits inside it. Per branch: V0 turns
    p50 121.1 ms and p95 409.0 ms, V1 turns p50 2,836.7 ms and p95 3,667.0 ms.
  - Bands, 21/18/21 sessions: easy @1 0.810 and @5 0.952, medium @1 0.889 and @5 1.000,
    hard @1 0.571 and @5 0.905. Median turns to satisfied at k=5 is 2.0. Exact-item@5 is
    0.050. Shopper as apparatus: 137,130 tokens over 438 turns, 0 unparseable replies,
    0 of 60 sessions ending on a false accept, 12 of 60 on a repeated utterance.
  - **Apparatus note, harmless but worth the line:** the run exited 1 while succeeding.
    `status=$?` in the zsh runner fails because `status` is read-only in zsh, so the
    script died after the harness had already written its output. The run file was
    complete. Fixed to `run_status`.
  - **A preview from a smoke run was wrong in an instructive way.** A completed 1-seed V4
    trace showed **100% of turns routed to V0**. That was not the classifier failing: one
    seed is weighted toward opening turns, which by their nature add constraints. The V1
    routes come from later refinement turns. A routing split must be read over whole
    sessions, never over a prefix of them.
- What it means / next step: **H6 is answered, positively, and it is the first time any
  architecture in this project has beaten its comparator on cost without losing accuracy.**
  The mechanism is worth stating precisely, because it is not "routing works": the router
  predicts *V0's known failure mode* rather than guessing at difficulty. D50 measured that
  failure (V0 shows a byte-identical page on 55.5% of its turns) and it occurs exactly when
  V0's parse finds nothing new to search with, which a vocabulary lookup can detect for
  free. The win is a dividend of the failure labelling, not an independent idea. Two
  caveats travel with it: the ceiling still binds at k=5 (0.950 against 0.967 is inside the
  saturated band), which is why the constraint-precision tie matters more than the
  satisfied@5 tie; and the split depends on how the shopper talks, as D51 warned, so these
  numbers belong to the LLM shopper and not to a script. Next: D54 records the result, and
  Blog 2's section 7 can be written from it.

## 2026-11-27: verifying the docs against the run files, and three figures that were quoted wrong

- Question: after an edit pass over every document, do the numbers still say what the runs
  say? The edit itself was punctuation only, so the real question is broader and had never
  been asked: **has any headline figure drifted from its source?**
- Setup: re-derived every headline number directly from `eval/runs/*.json` rather than
  reading the prose, plus a digit-token comparison of both sides of the word-diff for every
  file the punctuation pass touched.
- Result (numbers):
  - **The punctuation pass moved nothing.** Digit tokens are identical on both sides of the
    diff for all ten files, including all 1,371 in the densest one. The two files flagged as
    differing only *removed* figures (the Blog 1 material cut to Blog 2) or *added* them (a
    new file), with none altered.
  - **Three figures were quoted wrong, all of them citation errors rather than measurement
    errors.** Each was right where it was first measured and wrong where it was later used.
    - `V1 beats V0 by +0.283 at k=1 (p=0.0015)` is **reval-v1, the four-tool V1**, against
      the pilot's V0. The shipped V1 against the same V0 in the same run is **+0.267, 19
      paired wins to 3, p=0.0009**. The error matters because D43(a) had just concluded the
      four-tool V1 should not ship, so V4's stated premise rested on an agent the same
      decision had rejected. The conclusion survives the correction; only the attribution
      was wrong.
    - `24.5 ms against 2,662 ms, ~100x` is `pilot-dev-rebanded`, the run *before* the
      negation fix. Like for like on `pilot-dev-negation-fixed`, whose accuracy figures sit
      beside it everywhere, is **35.5 ms against 3,022 ms, ~85x**. Blog 1 was worse again:
      `2,662 ms against 35.5 ms, about 75x` took V1's latency from one run and V0's from
      another, and the ratio was arithmetically consistent with itself.
    - `success@k` at k=5 spans **0.017 to 0.033**, not 0.017 to 0.050. The 0.050 is V2 at
      k=10.
  - **Everything else checked out exactly.** Verified against the run files: the gate (V2
    3-0 at k=1 p=0.25 and 1-0 at k=5 p=1.00; V3 6-12 at k=1 p=0.2379 and 3-1 at k=5
    p=0.625); satisfied@5 of 0.900 / 0.917 / 0.933 under parity; the shipped V1 at 0.967
    against the four-tool 0.900, 0-4 paired, p=0.125; V3 composing on 374 of 449 turns
    (83.3%) against V1's 4 of 427 (0.9%); V3 at 37.6 calls and 12,719 tokens against 14.2
    and 4,070, which is 2.6x and 3.1x; S3 picked 0 of 431 by V3 and 8 of 430 by V1-full;
    399 of 427 re-validation turns plain `search_text`; MAST over exactly 240 sessions and
    1,732 turns with every percentage in the table reproducing; the probe's four arms at
    8.3 / 15.0 / 56.7 / 75.0 with relevance shares 20.0 / 66.7 / 52.9 / 20.0 and floors
    92.9 / 85.7 / 85.7 / 85.7; and the full constraint-precision table including
    V1 minus V0 = +0.140 [+0.060, +0.217], 29-10.
- What it means / next step: the useful part is the shape of the failure, recorded as D53.
  **A number is correct when measured and becomes wrong when copied, because copying strips
  the run it came from.** The Blog 1 latency sentence is the sharpest case: its two figures
  were from different runs, yet the ratio it stated was arithmetically consistent with the
  pair, so it read as checked. **A figure that agrees with its neighbours has not thereby
  been checked against its source.** Re-deriving from the run files is the only thing that
  surfaces this, and reading the prose never will. The fix that makes the class impossible
  rather than merely caught is a results table generated from the run files instead of
  hand-copied, which is now the revisit condition on D53.

## 2026-11-27: the ceiling lifts retroactively: the two metrics on the record bracket the useful range

- Question: four decisions now carry the same caveat. D40, D43, D48 and D49 all say a result
  is *not measurable here* because `satisfied@5` is pinned at 1.000 on the easy and medium
  bands. Listed as an M3 stretch item: lift the ceiling with a held-out split, a k=1-weighted
  metric, or a near-duplicate catalogue subset. All three mean re-running everything.
- Setup: `eval/metrics.py` gains `constraint_precision_at_k` and `best_turn_precision`;
  `eval/precision_report.py` reports over recorded runs with a paired bootstrap (seed 17,
  2000 resamples). V0 from `pilot-dev-negation-fixed.json`, V1/V2/V3 from `reval-v*.json`
  under tool parity (D42). 8 tests. **No re-run, no model call.**
- Result (numbers):
  - **The diagnosis first, and it is worse than "the task is too easy".** `satisfied@5`
    saturates: 0.833 to 0.967, easy and medium at 1.000, four sessions of headroom in a
    60-session run. `success@k`, the exact target in the top k, **floors**: 0.000 at k=1
    for every architecture, and 0.017 to 0.033 at k=5. ~125 shoes satisfy any four-attribute
    description (M1), so the exact target is essentially never found. **The two metrics on
    the record bracket the useful range without covering it.** One cannot go up, the other
    cannot come off the floor.
  - Best-turn constraint precision@5, meaning what *fraction* of the page satisfies every target
    constraint, best turn of the session, sits between them with room at both ends:

    | | mean [95% CI] | median | at 1.000 | at 0.000 |
    |---|---|---|---|---|
    | V0 | 0.437 [0.360, 0.510] | 0.400 | 4/60 | 10/60 |
    | V1 | 0.577 [0.503, 0.647] | 0.600 | 9/60 | 6/60 |
    | V2 | 0.597 [0.523, 0.667] | 0.600 | 11/60 | 5/60 |
    | V3 | 0.530 [0.450, 0.603] | 0.600 | 7/60 | 4/60 |

  - Paired on the same (target, seed): **V1 minus V0 = +0.140 [+0.060, +0.217], 29-10,
    separated.** V1 minus V2 = -0.020 [-0.043, +0.000], 1-4. V1 minus V3 = +0.047 [-0.027, +0.123],
    20-17. V3 minus V2 = -0.067 [-0.140, +0.007], 15-22.
  - **Resolution, which is the actual gain**: V1 against V0 was 8-0 on `satisfied@5` and is
    **29-10** here; V1 against V3 was 3-1 and is 20-17. Roughly five times the usable
    comparisons from the same sessions.
- What it means / next step: **the ceiling lifts without re-running anything.** The metric
  is computable from every run already on disk, so the resolution is retroactive, which is
  worth more than the stretch item asked for, since a harder split would have invalidated
  every number already recorded rather than sharpening it.
  **And it changed no verdict, which is the point.** D43 said no variant beats V1 and that
  still holds on a metric that *could* have shown otherwise: V2's -0.020 interval touches
  zero and rests on 5 differing sessions out of 60, V3 is 20-17. The "not measurable here"
  caveat is now partly discharged rather than repeated: the honest statement becomes *not
  different on a metric with headroom*, which is a result rather than an apology.
  V1 over V0 strengthens from 8-0 to 29-10 and stays the project's one clean separation.
  Recorded as D52. Remaining ceiling work, now optional rather than blocking: a near-duplicate
  catalogue subset would make `success@k` informative, which no metric change can.

## 2026-11-27: MAST labelling: the largest failure mode belongs to the baseline, and H5 is unanswerable as posed

- Question: the architecture doc has said since M1 that failed sessions get labelled with a
  taxonomy adapted from MAST (Multi-Agent System Failure Taxonomy, Cemri et al.,
  arXiv:2503.13657, 14 modes in 3 categories, kappa 0.88). Nothing had done it. Also open
  since M1: **H5**, the false-attribute-claim rate, a metric the architecture doc lists and
  nothing has ever measured.
- Setup: `eval/failure_labels.py`, deterministic rule detectors over recorded runs plus the
  attribute store, with no model calls, so it is free, reproducible and unit-testable. 240
  sessions, 1,732 turns: V0 and V1 from `pilot-dev-negation-fixed.json` (the shipped
  two-tool configuration) and V2, V3 from `reval-v2/v3.json` (four-tool parity, D42).
  22 tests in `tests/test_failure_labels.py`.
- Result (numbers), per 100 turns:

  | mode | V0 | V1 | V2 | V3 |
  |---|---|---|---|---|
  | FM-1.1 disobey task specification | 29.0 | 27.8 | 29.9 | 30.1 |
  | FM-1.2 disobey role specification | 0.0 | 0.0 | 0.0 | 0.0 |
  | FM-1.3 step repetition | **55.5** | 7.1 | 8.2 | 3.3 |
  | FM-1.4 loss of conversation history | 37.6 | 43.0 | 41.8 | 45.9 |
  | FM-1.5 unaware of termination | 9.7 | 10.5 | 9.8 | 10.9 |
  | FM-2.2 fail to ask for clarification | 2.3 | 0.5 | 1.2 | 0.9 |
  | FM-2.3 task derailment | 0.0 | 0.0 | 0.0 | 0.4 |
  | FM-2.6 reasoning-action mismatch (**H5**) | 4.6 | 1.9 | n/a | n/a |
  | FM-3.1 premature termination | 0.9 | 0.2 | 0.2 | 0.7 |

  - **The single largest label in the project belongs to the conventional pipeline, not to
    any agent: V0 shows a byte-identical page on 55.5% of its turns**, against 7.1% for V1
    and 3.3% for V3. The demo script has been showing this as an anecdote (say "something
    a bit dressier" and the same ten shoes come back) since M2. It is not an anecdote. It
    is more than half of every V0 conversation.
  - **H5 is measured for the first time: V0 4.6%, V1 1.9%.** Dominated by one claim,
    "full-grain leather", which the catalogue distinguishes from plain Leather and the
    models do not.
  - **H5's hypothesis cannot be tested as posed.** It reads "a critic reduces the rate of
    false attribute claims", and the only variant with a critic is V3. But V2 and V3 speak
    exactly once per turn and that once is *before* retrieval: the talker is handed no
    results on purpose, precisely so it cannot invent any. **Neither ever tells the shopper
    what was found.** There is no claim about the page for a critic to catch, so the metric
    does not apply to the two variants the hypothesis is about.
  - That also reframes **D43(b)**. V2's case was a 335 ms head start to first speech. The
    head start is real, but what arrives in it is a restatement of the request, not a
    description of results. V2 restates on 16.4% of turns, V3 on 14.3%, V0 and V1 on 0.0%
    and 1.9%. It is not a faster description; it is a different and emptier sentence.
  - **Five of the fourteen modes are not detectable here, and are printed as such.** Three
    need inter-agent messages the run files do not record; FM-3.2 is a property of the
    design rather than of a session (only V3 has a verification role at all); FM-3.3 needs
    the critic's per-turn verdict, which is not recorded. Six more are marked n/a for V0
    and V1, which have no second agent to misread. Printing 0.0% for "ignored other
    agent's input" against a keyword pipeline would read as a clean bill of health for
    something that cannot happen.
- What it means / next step: **three drafts of these detectors were wrong before any number
  was reported, and all three failed the same way: they labelled prompted behaviour as
  failure.** A first-person opening scored FM-1.2 at 99.8% until I read the talker prompt,
  which *tells* it to say what it is about to look for. Exact value matching scored H5 at
  43.5% until I read the flagged lines and found "athletic shoes" called false against a
  page of *Sneakers and Athletic Shoes*. Near-verbatim restatement scored FM-1.2 at 16.4%
  until the V2 docstring turned out to specify restatement. Each was caught by reading raw
  output rather than the aggregate, which is the eleven faults' lesson arriving on schedule,
  and the detectors now carry tests whose job is to assert that something is **not** a
  failure. Recorded as D50. A separate near-miss: `satisfies()` accepted a bare string and
  iterated it as letters, so every label read as total failure with no error anywhere; the
  shipped caller wraps correctly so nothing in the product was affected, and the function
  now raises.

## 2026-11-27: the agents can choose; they were never asked to. Tool selection is presentation, not capability

- Question: D48 left three candidates for why no agent picks `search_relevance` -- the menu,
  the prompt, or `qwen3:8b` itself. The third matters most, because if an 8B model cannot
  make the call then every architecture number in M2 is a result about that model rather
  than about architecture.
- Setup: `experiments/tool_choice_probe.py`. 60 real decision points replayed out of
  `eval/runs/s3-V1-full.json` (only turns with something on screen, so every one was a
  genuine choice), one model call each, no retrieval and no shopper. `qwen3:8b` via Ollama,
  temperature 0, V1's live `TOOL_PROMPT`. Four arms, each changing exactly one thing against
  the shipped configuration: **B** moves `search_relevance` ahead of `search_composed` and
  changes nothing else; **C** rewrites each menu line to say *when* the tool is for (naming
  the situation, never the cost -- D42); **D** leaves the menu verbatim and adds one sentence
  to the prompt saying that a shopper reacting to what is on screen is a reason to refine.
  Plus 14 hand-written turns where the coarse call has one defensible answer.
  Criteria fixed in the module docstring before the run. ~300 calls, under ten minutes.
- Result (numbers):

  | arm | refines | search_relevance | relevance share of refinement | floor |
  |---|---|---|---|---|
  | A shipped | 5/60 (8.3%) | 1 | 20.0% | 92.9% |
  | B order only | 9/60 (15.0%) | 6 | **66.7%** | 85.7% |
  | C wording only | 34/60 (56.7%) | 18 | 52.9% | 85.7% |
  | D prompt only | **45/60 (75.0%)** | 9 | 20.0% | 85.7% |

  - **The faithfulness gate passes to two decimal places.** Arm A refines on 8.3% of turns
    against the session run's 8.4% (36 of 430), and sends 20.0% of those to
    `search_relevance` against the run's 22.2%. A single-call probe with no state reproduces
    a 2.5-hour session run's tool distribution, which is what licenses everything below.
  - **Criterion 4 does not fire: the model is not the problem.** The floor is 85.7-92.9%
    across every arm. Asked a question with one defensible answer, `qwen3:8b` gets 12 or 13
    of 14. The two it misses are the same two each time, and both are the *fine* call, not
    the coarse one -- "something like that but in suede" and "more like that last one" both
    draw `search_similar`, which is a reasonable reading of an ambiguous sentence.
  - **Criterion 1 fires, and it is the cheapest finding in the milestone.** Moving one line
    up the menu, changing no words, takes `search_relevance` from 1 pick to 6 and from 20%
    of refinement picks to 66.7%. The three refinement lines are near-synonyms -- "take one
    shown shoe and change it" against "change one shown shoe, using the whole page to judge
    what fits" -- so with nothing to separate them the model takes the one offered first.
  - **Wording is larger than ordering.** Saying when each tool is for nearly septuples the
    refinement rate (8.3% -> 56.7%) without touching the prompt.
  - **Criterion 3 could not fire as written, and that is a pre-registration failure, not a
    null result.** It required D above 20% *while A was under 5%*. A came in at 8.3%, so the
    conjunct is false and the criterion is void -- while the effect it existed to detect is
    the largest in the table, 8.3% -> 75.0%. The bar was set from the re-validation's 0.9%
    figure without checking what the full-menu agent actually did. Recording it rather than
    quietly relaxing it.
  - **The nudge fixes the coarse call and worsens the fine one.** Arm D refines 45 times and
    sends 36 of those to `search_rewritten`, the strategy measured at ~485x S1's latency
    (D41), while `search_relevance` falls back to 20%. Telling the model to refine does not
    tell it what to refine with, and the default it reaches for is the most expensive one on
    the menu. D42 forbids cost hints in the menu, so this cannot be fixed by warning it off.
  - `search_composed` is picked 0-1 times in every arm, yet V3 chose it 281 times in 431
    session turns. The probe replays V1's prompt only, so that gap is about V3's prompt and
    is not measured here.
- What it means / next step: **the agents were never asked to choose; they were handed five
  near-identical labels and a prompt that does not mention refinement.** The capability is
  there and the presentation wastes it. This reverses the natural reading of D48 -- "the
  agents cannot choose" becomes "the menu could not be chosen from" -- and it means M2's
  architecture results are *not* disqualified as results about `qwen3:8b`.
  **Important limit: nothing here shows that picking `search_relevance` more often helps.**
  The probe measures what gets chosen, not whether the choice was right; there is no oracle
  over which refinement tool a turn deserves. Arms B and C show the distribution is an
  artefact of presentation, not that a better distribution scores better. That needs a
  session run, which is D48's own point arriving one level down. Recorded as D49.

## 2026-11-26: S3 in sessions -- the offline win does not transfer, because nothing picks it

- Question: `search_relevance` (S3) scored the best cons@10 of any strategy offline (D45).
  Does that survive contact with an agent that has to *choose* it? Prediction recorded
  before the run: **mostly it will not**, because these agents overwhelmingly do not refine
  -- 399 of 427 turns in the re-validation were plain `search_text` -- and a strategy that
  is never selected cannot help. If so the failure is about tool choice, not about S3.
- Setup: `eval/run_harness.py`, dev split (20 targets x 3 seeds = 60 sessions per variant,
  ~430 turns each), seed 17, `--shopper llm` (`llama3.2-vision:11b`), `--agent-backend
  ollama` (`qwen3:8b`), `marqo-fashionclip`, numpy backend, top_k 10, max_turns 8,
  commit ffdd0ee. Three arms: **V1** (shipped two-tool menu, cannot reach S3 -- the
  control), **V1-full** (all five tools incl. `search_relevance`), **V3** (four-role team,
  which defaults to `ALL_TOOLS` and so also carries S3). Runs in
  `eval/runs/s3-V1.json`, `s3-V1-full.json`, `s3-V3.json`. 2h33m wall clock.
- Result (numbers):
  - **S3 was chosen on 8 of 430 turns by V1-full (1.9%) and on 0 of 431 turns by V3.**
    V3's menu was verified, not assumed: `V3SpecialistTeam` defaults to `ALL_TOOLS`, which
    now contains `search_relevance`. It had the tool for every turn and never took it.
    V3's picks: `search_composed` 281, `search_rewritten` 79, `search_text` 71.
  - satisfied@5 / @1, 95% bootstrap CI: V1 **0.967** [0.917, 1.000] / 0.750;
    V1-full 0.933 [0.867, 0.983] / 0.717; V3 0.933 [0.867, 0.983] / 0.733.
    Paired sign tests against the control: V1-full 0-2 at k=5 (p=0.50), V3 0-2 at k=5
    (p=0.50). Nothing moves, in either direction.
  - The seven sessions where S3 *was* picked: five identical outcomes to the control,
    one better at k=1, one worse. Net zero on n=7.
  - **Replication check**: V1 against its own M2 pilot run on the same (target, seed)
    pairs came back 0-0 at k=5, 2-1 at k=1, delta +0.000/+0.017. The harness reproduces a
    fortnight-old run across a large refactor, so the three numbers above differ by menu,
    not by drift.
  - Latency: V1 p50 2.70s / p95 3.30s; V1-full 2.99 / 3.62; V3 6.43 / **19.84**.
    Cost: 14.3 calls and 3,760 tokens for V1, 37.0 and 12,434 for V3.
  - Incidentally re-confirms D43(a) on fresh data: more tools make V1 *worse*
    (0.967 -> 0.933 at k=5).
- What it means / next step: the prediction held, and the bottleneck is now named. S3 is a
  better retriever than S1 or S2 on the same query (D45) and that is still true; it simply
  never gets asked. **The agents' deficit is tool selection, not tool quality** -- which is
  the same wall from the other side of D43, where giving V1 more tools cost it accuracy.
  Two things follow. First, no further retrieval strategy is worth building until an agent
  can be shown to pick the right one; S4 would land in the same dead letter box. Second,
  this is the first clean quantitative handle on a *failure mode* rather than an outcome,
  and it is exactly what the M3 MAST labelling is for. Recorded as D48. S3 stays in the
  codebase and off the shipped menu (`DEFAULT_TOOLS`, D43) -- it costs nothing there and
  the offline number stands as the ceiling a selector would be reaching for.

## 2026-11-26: S3 (Rocchio) beats S1 and S2 at 350x less cost -- and not for the reason it was tried
- Question: S1 adds and S2 rewrites; neither can express absence (D41, and D31 at the slot
  layer). Rocchio is the only strategy with a subtraction term. Does it rescue negation?
- Setup: `eval/rocchio_probe.py`, the same 400 mined pairs as S2, same 160/240 split, same
  `score_queries`, seed 17, embeddings `fashion`. Round one is S1 at the tuned alpha; the
  top 10 are labelled and round two is
  `normalize(q_s1 + beta*centroid(liked) - gamma*centroid(disliked))`. gamma and beta tuned
  on dev (best 0.50/0.75), each arm given its own tuning so none is handicapped.
- **The labels are an oracle on purpose.** The attribute store is asked which of the ten
  still carry the value being moved away from. That is better information than a shopper
  glancing at a photo, and it is the point: this is the best case. If the mechanism cannot
  win here, no amount of feedback-capture work would have rescued it.

- **Result (held out, 240 pairs).** `eval/runs/s3-rocchio.json`.

  | strategy | new@10 | old@10 | cons@10 | clean@10 | s/query |
  |---|---|---|---|---|---|
  | S1 | 0.450 | 0.408 | 0.115 | 0.098 | 0.0021 |
  | drop-and-slide | 0.539 | 0.221 | 0.130 | 0.125 | 0.0021 |
  | S3 negative only | 0.557 | 0.256 | 0.125 | 0.112 | 0.0028 |
  | S3 positive only | 0.594 | 0.279 | 0.151 | 0.137 | 0.0028 |
  | **S3 full Rocchio** | **0.683** | **0.105** | **0.150** | **0.145** | **0.0028** |

  Paired on cons@10: S3 - S1 **+0.035 [+0.020, +0.050]** (68W/18L); S3 - drop-and-slide
  **+0.020 [+0.007, +0.033]**. For comparison S2 scored 0.141 cons@10 at 0.973 s/query, so
  **S3 edges S2 at roughly 350x less cost** -- 0.7 ms over S1, against a model call.

- **It does not win for the reason it was tried.** The positive-only arm scores 0.151 and
  the full form 0.150: `S3 - S3-positive-only` is **-0.001 [-0.013, +0.011]**. All of the
  cons@10 gain is "more like the ones you kept". The subtraction contributes nothing to it.
- **But the subtraction is the only thing that ever removed the old value**: old@10 0.408 ->
  0.105, a 74% cut, where S1, S2 and the positive term all leave it between 0.22 and 0.41.
  Negation *is* solvable in embedding space. It was never solvable in text.
- **The eleventh measurement fault, found by taking the result seriously.** cons@10 asks
  whether a shoe has everything wanted; it never asks whether it still has the thing the
  shopper asked to be rid of, because a Zappos shoe can list Pull-on *and* Zip. So the
  headline metric of this whole project is **structurally blind to negation** -- the one
  thing a negative term exists to do. Added `clean_at_10` (cons@10 with absence required):
  on it, negative-only *does* separate from S1, **+0.015 [+0.006, +0.025]**, where on
  cons@10 it did not. The strategy had not failed; the metric could not see it.
- **The catch that decides what to build.** The winning arm needs *positive* labels -- which
  shoes the shopper liked. Spoken feedback like "but with a zipper" is negative information,
  and the negative-only arm does **not** beat drop-and-slide (cons@10 -0.007
  [-0.016, +0.003]). So S3's value is reachable only with an affordance the product does not
  have: "more like this one", not "not like those".
- What it means / next step: recorded as D45. S3 is worth landing, but as *positive*
  relevance feedback, which is a different feedback-capture job from the negation thread
  that motivated it -- and `clean_at_10` should be reported beside cons@10 from here on,
  because four strategies have now been compared on a metric that could not see negation.

## 2026-11-26: S3 built as a tool, and the negation rule that won on dev and lost on held out
- Question: S3 was approved for full implementation with the sharp negation rule included.
  Does that rule survive the split it was not tuned on?
- Setup: `s3_parsed_sharp` arm in `eval/rocchio_probe.py`. *Disliked* narrows from "everything
  failing the request" to "carries the value the shopper is moving away from", which at serve
  time is the **base item's own value** in the slot they asked to change -- known without
  asking anyone. Same pairs, same split, same tuned gamma and beta. Commit e0cd684.
- **Result: it wins on dev and loses on held out.** Dev cons@10 +0.011 [+0.000, +0.022] over
  the blunt rule; held out **-0.005 [-0.010, +0.000]**, and on clean@10 **-0.005
  [-0.010, -0.000], separated** -- significantly worse on the metric it was built for.
- Why: it marks **2.6 shoes a turn against 3.8**. The smaller set makes a noisier centroid, so
  being right about *which* shoes costs more than it buys. Precision in the labels is not the
  binding constraint; the number of them is.
- **It would have shipped on the dev number alone.** That is the same split-dependent trap as
  the difficulty re-banding (D29) and the `20 // 3` dev-split bug, and the reason the rule was
  measured rather than reasoned about. Built, reachable as `label_shown(..., sharp=True)`,
  **off by default** (D47).
- **This bounds the negation finding.** Under oracle labels the subtraction cut old@10 from
  0.408 to 0.105. Neither serve-time arm gets near that: both sit at 0.211-0.215. So negation
  *is* solvable in embedding space, but **not from the request alone** -- the gap is the
  difference between knowing the shopper rejected pull-on and knowing which shoes are pull-on
  in a way that is worth subtracting. That is the honest version of the claim for the report.
- Also landed: `search_relevance` as a fifth shared tool (D46), judging the page rather than
  `session.shown`, with `tool.slots`, `tool.liked` and `tool.disliked` as span attributes;
  `clean_at_10` moved into `alpha_sweep.score_queries` so every strategy on the record is
  reported on both metrics. Verified end to end against the real catalogue: an Elastic Gore
  boot refined with "but with a zipper" returns 10 of 10 zippered shoes, base excluded.
- What it means / next step: a harness run measures S3 in sessions. The menu is now five
  tools, so V3 and the `-full` agents differ from what the re-validation measured; pairing is
  against V1's own run in the same batch, not against the older numbers.

## 2026-11-26: S3's labels were never an oracle, and it ships without feedback capture
- Question: S3's win comes from the positive term, and a voice session produces almost no
  positive feedback -- across 1,304 shopper turns in the re-validation, 33.1% carry negation,
  0.5% point at a specific shoe and **0.0% do both**. So where would `liked` come from?
- **The premise was wrong, and I had written it into D45.** The labels were called an oracle
  because they are read from the attribute store. But the attribute store *is the catalogue*,
  and the serving system has it. The only genuine oracle in this probe is the hidden target.
  At serve time the system knows what it just showed and knows its own catalogue, so once the
  request is parsed into a slot and a value it can label the ten itself. **The shopper is
  never asked anything.** No affordance, no capture, no change to the voice loop.
- Setup: new arm `s3_parsed` in `eval/rocchio_probe.py`. Labels come from **V0's rule
  parser** on the feedback text, not from the mined pair, so a misparse propagates; and
  *disliked* is everything failing the request rather than only what carries the old value,
  which sweeps in shoes whose slot is blank. Harder than the oracle arm on both counts.

- **Result (held out, 240 pairs).** cons@10 **0.157** -- the best arm measured, above the
  oracle's 0.150 and S2's 0.141.

  | paired on cons@10 | delta | |
  |---|---|---|
  | s3_parsed - S1 | **+0.042 [+0.028, +0.056]** | 59W/7L |
  | s3_parsed - drop-and-slide *(given perfect labels)* | **+0.027 [+0.012, +0.043]** | 56W/33L |
  | s3_parsed - s3_rocchio *(perfect labels)* | +0.007 [-0.006, +0.022] | no difference |

- **Perfect labels are worth nothing.** The serve-time arm matches the oracle arm. The
  conservative comparison is the second row: S3 with *parsed* labels against drop-and-slide
  with *perfect* ones, and S3 still separates.
- V0's parser found the changed slot in 240/240 pairs, but **60 of 240 parsed to nothing** --
  `Slots` has no `toe_style`, so that feedback yields no constraint and S3 falls back to S1.
  The win survives a quarter of turns doing nothing.
- The parsed arm is worse at *removing* the old value: old@10 0.215 against the oracle's
  0.105, and on clean@10 it does not separate from drop-and-slide (+0.010 [-0.003, +0.022]).
  "Fails the request" is a blunter negative than "carries the old value". The cons@10 win is
  real; the negation win needs the sharper rule, which does need the old value identified.
- What it means / next step: S3 lands with **no feedback-capture prerequisite**, which has
  been attached to it since D40. `SessionState.liked`/`disliked` stay unused for now; the
  labels are derived per turn from `last_results` and the parse. D45 amended; D46 records the
  build. Remaining work is the tool, the metric and a harness run -- about a day, not three.

## 2026-11-26: D43 applied, and a tenth fault that ran the other way
- Question: what changes in the code once the gate has failed?
- Setup: commit after 0754c17, 395 tests.
- **Applied.** V1 and V2 now default to the two search tools and are named `V1` and `V2`;
  the four-tool agents parity needs are `V1-full` and `V2-full`. The name is derived from
  the tool set by `toolmenu.variant_name`, never passed, so a run file cannot record a
  four-tool agent under a two-tool name. The UI and `--variant` now default to V2.
- **The tenth measurement fault, and the first that ran the other way.** `build_live`
  constructed the architecture inline and never called `attach_rewriter`, while the harness
  always did. So from D42 onward, a V3 turn that chose `search_rewritten` raised a
  `RuntimeError` in the browser while the identical turn passed under eval -- about 2% of
  V3's turns and 4.4% of V1's. Every earlier fault this milestone made the *measurement*
  wrong; this one made the *product* wrong and left the measurement right, which is worse,
  because the harness kept reporting a system that was no longer the one being served.
- Two things made it survivable. `search_rewritten` **raises rather than quietly falling
  back to S1** -- a strategy that silently became a different strategy would have been the
  worst possible failure for a comparison whose whole subject is which strategy wins -- so
  it failed loudly. And it was invisible because it was untestable: `build_live` needs an
  index and a CLIP encoder on disk. Extracting `build_architecture` made it a three-line
  test over every variant. Recorded as D44.
- What it means / next step: the harness and the API construct architectures through two
  different functions. That is the actual defect; the missing rewriter was a symptom.

## 2026-11-26: re-validation with S2 available: predictions, written before the run
- Question (D40): with S2 on the menu, does any multi-agent variant beat the single agent?
  The answer decides whether V4 routes to V2/V3 or becomes a V0/V1 router.
- Setup: V1, V2, V3 on the dev split, 20 targets x 3 seeds = 60 sessions each, LLM shopper,
  `--agent-backend ollama`, `qwen3:8b` thinkers and `qwen3:1.7b` talker. **All three offered
  the same four tools (D42)**: `search_text`, `search_similar`, `search_composed` (S1) and
  `search_rewritten` (S2). V0 is not re-run -- it has no tools and no model call, so its
  numbers cannot move; the pilot's V0 is reused for pairing. Commit d399416.
- **Why parity had to come first.** Through M2 only V3 could reach S1, so the V1-versus-V3
  comparison was already partly about the toolbox. Giving S2 to V3 alone would have produced
  a V3 win that said nothing about multi-agent at all. This is the fourth time in M2 that
  getting the apparatus right has been most of the work.
- **The pre-registered gate (D40), unchanged:** V4-as-specified is justified only if some
  variant beats V1 paired at k=1 or k=5 with p < 0.05. Otherwise V4 is a V0/V1 router or is
  dropped.
- **Predictions:**
  - **No variant beats V1, and the gate fails.** This is the same prediction as D40 and the
    reasoning is unchanged: S2 is a *shared* tool, so it lifts whoever picks it well, and the
    ablation already showed strategy was not what separated V3 from V1 -- `no-retrieval`
    forced V1's strategy onto V3 and V3 got *worse*.
  - **V1 improves against its own M2 number**, because it has gained two tools it never had.
    If it does, the honest reading is that part of M2's "V1 ties V3" was V1 fighting with one
    hand tied, and the correct baseline was always the four-tool agent.
  - **V2 still ties V1 exactly.** Its talker cannot touch retrieval, and parity does not change
    that. This is the apparatus control again: a V2 that *stops* tying V1 means the wiring
    changed something it should not have.
  - **The ceiling binds.** V1 is at 0.967 satisfied@5 with easy and medium both 1.000, so
    almost all of the headroom is at k=1 and on the hard band. Read those two; satisfied@5 can
    barely move.
  - **S2 will be picked, but not often, and cost will rise.** The retrieval agent used
    `search_similar` once in 432 turns when it had three tools; a fourth that needs a base item
    and a feedback phrase is not obviously easier to choose.
- **Result (2026-11-26, 17:26). The gate fails. Two of the five predictions were wrong.**
  `eval/runs/reval-v1.json`, `reval-v2.json`, `reval-v3.json`; 60 sessions each, 1,304 turns.

  | | satisfied@1 | satisfied@5 | calls/session | tokens/session | time to results p50 |
  |---|---|---|---|---|---|
  | V1 | 0.750 [0.633, 0.867] | 0.900 [0.817, 0.967] | 14.2 | 4,070 | 2.78 s |
  | V2 | 0.800 [0.700, 0.900] | 0.917 [0.850, 0.983] | 14.6 | 4,075 | **1.52 s** |
  | V3 | 0.650 [0.533, 0.767] | **0.933** [0.867, 0.983] | 37.6 | 12,719 | 6.22 s |

  Paired against V1 on (target, seed): V2 is 1-0 at k=5 (p=1.00) and 3-0 at k=1 (p=0.25);
  V3 is 3-1 at k=5 (p=0.63) and **6-12 down** at k=1 (p=0.24). **Nothing clears p < 0.05 in
  either direction.** Against the pilot's V0 all three still win at k=1 (note every
  figure in this list is a **re-validation** variant, so "V1" here is the *four-tool*
  agent, not the shipped one; D53 records where that was later misquoted): V1 +0.283
  (p=0.0015), V2 +0.333 (p<0.0001), V3 +0.183 (p=0.027). With roughly a dozen paired tests
  here, only the V0 comparisons survive a Bonferroni-style correction.

- **Prediction scorecard.**
  - *No variant beats V1, the gate fails* -- **right**, and for the stated reason.
  - *V1 improves with two more tools* -- **wrong, and backwards.** V1 fell from 0.967 to
    0.900 satisfied@5, 0-4 paired (p=0.125). So M2's "V1 ties V3" was not V1 fighting
    one-handed; the two-tool agent was already the better V1.
  - *V2 ties V1 exactly* -- **wrong; the control broke.** Pre-parity the two agreed on every
    one of 60 sessions. Under parity they disagree on three, all favouring V2, on sessions
    where they took different tool sequences. With two tools the choice was trivial and the
    tie was an artefact of that; with four it is a real decision and the two reasoners
    diverge. A V2-over-V1 reading is therefore unavailable: n=3 at p=0.25 is noise.
  - *The ceiling binds* -- **right.** Easy and medium satisfied@5 are pinned at 0.952/1.000
    for all three. Every difference lives at k=1 and in the hard band.
  - *S2 picked rarely, cost rises* -- **right.** 19/427 turns for V1, 20/428 for V2,
    10/449 for V3.

- **The finding the parity work actually bought: same menu, opposite dispositions.**
  Offered identical tools from one shared menu, V3's retrieval specialist picks
  `search_composed` on **374 of 449 turns (83%)** while V1 picks it on **4 of 427 (0.9%)**
  and falls back to `search_text` on 93%. This is not a capability difference and never was
  -- pre-parity V3 already composed on 85% of turns, and V1 had no composed tool at all.
  Narrowing an agent's job changes what it reaches for. That is the clearest thing M2 has to
  say about multi-agent systems, and it is a claim about *behaviour*, not about scores.
- **What that disposition buys and costs.** V3 has the best satisfied@5 of the three (0.933)
  and the best hard-band @5 (0.857 against V1's 0.762), and the *worst* @1 overall (0.650)
  and by a wide margin on the hard band (0.381 against V1's 0.571). Composition widens the
  neighbourhood: more right-kind shoes in the top five, the right shoe less often first.
  For a grid UI that is a defensible trade; for a one-shot answer it is the wrong one.
- **The result nobody predicted: V2 reaches results in 1.52 s p50 against V1's 2.78 s.**
  Checked against the pre-parity runs (1.86 s against 3.02 s), so the gap is older than this
  rewiring and survives it. The talker-reasoner split's payoff is not accuracy -- it never
  was, the talker cannot touch retrieval -- it is that composing the reply is off the
  critical path to the grid. satisfied@k has been hiding V2's only real argument all
  milestone.
- **Confound to state plainly:** the "V3 parity versus V3 pre-parity" row mixes two changes,
  tool parity and the D38 removal of the intent agent. V3 here is the four-role team. The
  calls-per-session drop from 43.7 to 37.6 (-14%) is D38, not parity.
- **What it means / next step:** D40's gate is resolved against V4-as-specified; recorded as
  D43. No variant earns a router. The two things worth carrying forward are behavioural, not
  statistical: V3's composition disposition (good at k=5, bad at k=1) and V2's latency.

## 2026-11-26: S2 beats S1 by a little and costs ~485x, and the prompt fix that should have helped did not
- Question: does the LLM rewrite (S2) beat embedding composition (S1)? H2. `alpha_sweep`
  brackets S1 with two degenerate cases that both fail for opposite reasons; neither is a
  serious competitor. S2 is the strong text baseline that sweep deliberately left out.
- Setup: 400 mined base/target pairs (one attribute differs), stratified by slot, seed 17,
  split 160 dev / 240 held-out. Embeddings `fashion`, S1 at the configured alpha, S2 rewriting
  through `qwen3:8b` via the router. Scored with `alpha_sweep.score_queries`, so every number
  is commensurable with the S1 numbers already on the record. Headline **cons@10**: what
  fraction of the top 10 satisfy the *whole* refined request. Paired by bootstrapping the
  per-query difference -- cons@10 is a fraction of the top ten, so a sign test would throw
  away most of the signal. `eval/strategy_compare.py`, commit bf8d3ac.
- **Result (held-out, corrected prompt):**

  | strategy | r@50 | new@10 | old@10 | **cons@10** | s/query |
  | --- | --- | --- | --- | --- | --- |
  | image-only (alpha=0) | 0.100 | 0.140 | 0.675 | 0.048 | 0.002 |
  | text-only | 0.033 | 0.697 | 0.119 | 0.034 | 0.002 |
  | **S1** | 0.142 | **0.450** | **0.408** | 0.115 | **0.002** |
  | **S2** | 0.146 | 0.393 | 0.443 | **0.141** | 0.973 |

  - **S2 wins on cons@10, and the direction is robust:** four paired measurements (2 splits x
    2 prompt versions) are *all* positive and all exclude zero -- dev +0.036 and +0.046,
    held-out +0.034 and +0.026. The held-out margin after the fix is +0.026 [+0.002, +0.050],
    which only just clears zero, so the honest claim is **a small consistent gain, not a
    decisive one**.
  - **It costs ~485x.** 0.973 s against 0.002 s per query. Affordable online -- a turn already
    costs 2.7 s against an 8 s budget -- but it means a tie would have been a loss, and a 23%
    relative gain has to be read next to a three-order-of-magnitude cost.
  - **S2 does not win the way you would guess.** S1 is *better* at getting the attribute the
    shopper asked for (new@10 0.450 against 0.393). S2 wins by preserving the **unchanged**
    attributes, which it writes out explicitly where S1 has to carry them implicitly through
    the image embedding. A real asymmetry: S2 reads recorded metadata, S1 reads the photograph.
- **The part worth keeping: the prompt fix that should have helped did not.**
  - Reading the rewrites (not the aggregates) showed the model was **adding** the new attribute
    rather than replacing the old: `'but with a zipper'` -> *"pull-on closure with a zipper"*,
    `'but with a lace up'` -> *"lace-up closure, pull-on style"*. It also echoed the shopper's
    "but ... instead" into what is supposed to be a description.
  - The prompt was corrected to demand replacement explicitly, and **the rewrites genuinely
    changed** -- the contradictions are gone from the examples, and "pull-on" is simply absent
    where it used to be contradicted.
  - **The metric did not follow.** old@10 moved 0.448 -> 0.443 on held-out. cons@10 went *up*
    on dev (0.148 -> 0.158) and *down* on held-out (0.149 -> 0.141): opposite signs, so the
    fix did not demonstrably change performance at all.
  - **Why, and this is the finding:** you cannot express "not X" to a CLIP text encoder by
    omitting X. Deleting "pull-on" from the query does not remove pull-on shoes from the
    results, because the rest of the description -- knee-high, leather, boot -- still selects a
    neighbourhood where pull-on is common. The catalogue's attributes are correlated, and the
    encoder has no way to represent an absence. Note text-only has the *lowest* old@10 (0.119)
    precisely because it mentions no base attributes at all.
  - **This is the second time this project has hit the same wall at a different layer.** V0's
    slot extractor could not represent negation and wrote the rejected value into the slot
    (D31, 24.6% of turns). S2 can say the words perfectly and still cannot make the embedding
    mean them. The limitation is not in the parser or the prompt; it is that a single dense
    vector has no syntax for "without".
- What it means / next step: S2 is worth having and is now reachable from the shared tools
  (`search_rewritten`, traced, with the rewrite recorded as a span attribute the way D37 taught
  us to record the base item). Both prompt versions stay on the record -- the first is the
  honest first measurement, on the D31 and D37 precedent. **It does not yet bear on the
  multi-agent question:** S2 is a shared tool, available to V1 exactly as much as to V2 and V3,
  which is the re-validation D40 sequences next. The negation finding is the more valuable
  result and belongs in the report regardless of how that run comes out.

## 2026-11-26: D38 applied: V3 ships with four roles
- Change: the intent agent is defaulted off. `V3` is now talker, preference, retrieval and
  critic; `V3-full` reproduces the five-role team. Commit follows this entry; 357 tests pass.
- Why defaulted off rather than deleted: every number on the record -- the pilot, the D37 fix
  run, the ablation reference -- was measured on five roles. Deleting the code would make them
  unreproducible, which costs more than the dead code saves. `V3-no-intent` resolves to the
  same team as `V3`, so the decision reads the same from either direction.
- Two things checked rather than assumed, both now tests: the shipping team **still reaches S1
  composition** (`refers_to` was the intent agent's only consumer, and the heuristic supplies
  it), and it spends exactly four purposes per turn with `v3_intent` absent.
- Cost: 43.7 -> 36.4 model calls and 14,534 -> 11,943 tokens per session, at unchanged
  accuracy (0.733 / 0.967, paired 0-0 against the five-role team at k=5).

## 2026-11-26: the two free roles are free together, and the leanest V3 still costs 2.1x V1
- Question: the ablation found `no-talker` and `no-intent` each cost nothing in accuracy.
  Roles can interact, so "free separately" does not entail "free together". `V3-no-talker-intent`
  drops both, leaving three LLM agents -- preference, retrieval, critic -- with a fixed reply
  standing in for the talker and the top-hit rule for intent.
- Setup: identical to the five lesions. 60 sessions, 20 dev targets x 3 seeds, same (target,
  seed) grid, `qwen3:8b` x3, LLM shopper, `--agent-backend ollama`. Started 09:56, commit 1ab0df2,
  `eval/runs/ablation-v3-no-talker-intent.json`.
- **Prediction, written before the numbers:** it lands on `no-intent`'s figures -- satisfied@1
  0.733, satisfied@5 0.967, roughly 29 calls per session -- because `no-talker` was identical to
  full V3 *turn for turn*, not merely equal in score, so removing it alongside intent should
  perturb nothing. A result away from that means the two roles interact, which nothing in the
  single-role runs could have shown.
- **What this run is not.** It is **not** D38's configuration. D38 proposes dropping intent and
  keeping the talker, which is `no-intent`, already measured at 0.733 / 0.967 on 36.4 calls.
  Dropping the talker as well gives up the ~335 ms to first speech that D35 says is the only
  thing it buys, and satisfied@k cannot see that cost. So a good result here is **not** an
  argument for shipping this configuration -- it is a check that the two lesions are additive.
  (I said in conversation that D38 was "extrapolated rather than measured". That was wrong, and
  correcting it is the reason this distinction is written down rather than left implicit.)
- **Result: the prediction was exact. The two lesions are perfectly additive.**
  `V3-no-talker-intent` is **identical to `V3-no-intent` on every number**: satisfied@1 0.733,
  satisfied@5 0.967, paired **0-0 at both k**, the same band split
  (1.000/0.714, 1.000/1.000, 0.905/0.524) and the same retrieval mix **turn for turn** --
  432 turns, 368 composed, 63 text, 1 similar. Only the cost moves: **36.4 -> 29.2 calls** and
  11,943 -> 10,412 tokens per session.
  - That is the talker proved inert for the second time, now in combination rather than alone,
    and it is the first direct evidence in this project that two lesions **compose** rather than
    interact. Worth having: "free separately" entailing "free together" is an assumption
    everywhere else in the ablation, and it was untested until now.
- **The number this run exists to produce:** the leanest V3 that preserves accuracy is
  **0.733 / 0.967 at 29.2 calls per session**, against V1's **0.733 / 0.967 at 14.0** --
  paired **0-0 at k=5 and 5-5 at k=1**. Dead level on both metrics at **2.1x the model calls**.
  That is the tightest form of the ablation's verdict: after deleting every role the data says
  is free, a three-agent team still costs twice a single agent and buys nothing measurable.
- What it means / next step: the additivity result makes D38 safer to act on -- dropping intent
  does not depend on the talker being present -- but **it does not change D38, which keeps the
  talker for the ~335 ms to first speech (D35) that satisfied@k cannot see.** The shippable
  configuration is still `no-intent` at 36.4 calls; this run's 29.2 is what that configuration
  would cost if responsiveness were worth nothing, and it is not.

## 2026-11-25/26: V3 ablation: the critic does the work, the intent agent is dead weight,
and my pre-registered prediction about composition was wrong
- **This entry was committed while the run was still going**, deliberately. The V3 result
  below held up under a fix that moved it because D37 fixed the reading in advance; the same
  discipline is cheap here and this milestone has eight measurement faults arguing for it.
  Commit b2754b1, launched 20:40.
- Question: which of V3's five roles does the work? Full V3 ties V1 at k=5 and costs 3.1x the
  calls, so every role has to justify roughly three model calls per session.
- Setup: five lesions, 60 sessions each (20 dev targets x 3 seeds, the same (target, seed)
  grid as every run since the negation fix, so all five pair against each other, against full
  V3 and against V0/V1/V2). `qwen3:8b` x4 + `qwen3:1.7b` talker, LLM shopper, `--agent-backend
  ollama`. One output file per lesion: `eval/runs/ablation-v3-no-<role>.json`.
  **A switched-off role is replaced by the cheapest sensible default, not deleted**, so each
  lesion asks "does this model call beat a heuristic" rather than "does the team survive
  losing this output". Only the first has an actionable answer. Every lesion but the critic
  keeps its graph node, so the topology is held constant and the lesion isolates the call.
- **Predictions, in the order they run:**
  - **`no-talker` is a known-answer control, and it runs first on purpose.** V2 settled that a
    talker cannot change retrieval, at 0 wins and 0 losses on 60 paired sessions, by construction
    (D35). So this lesion **must** score identically to full V3 at every k. If it does not,
    the ablation apparatus is broken and every later lesion is suspect. That is ~80 minutes of
    insurance on ~7 hours of work, and this project's record says buy it.
  - **`no-retrieval` is the one with a real prediction attached.** It replaces the strategy
    choice with a fresh text search every turn, which is exactly V1's strategy, with the other
    four specialists intact. D37 found that composing from a *retrieved* base inherits whatever
    the base got wrong, and that 85% of V3's turns compose. **So I expect this lesion to tie or
    beat full V3**, and if it beats it, S1-in-situ is a liability rather than the mechanism,
    which would be the single most consequential finding of M2, because the project has called
    refinement "the mechanism rather than a feature" since M1.
  - **`no-critic` removes the most spend** (the critic plus its retries) and the only cycle.
    Full V3 reaches the hard band's 0.905 *with* the retry-base fix, so the critic's rejections
    demonstrably do something now. I expect a measurable loss here; if there is none, the
    critic is the most expensive no-op in the system.
  - **`no-preference` needs the most careful reading and I expect to under-read it.** Neither
    the retrieval nor the critic prompt carries conversation history, so this lesion removes
    the team's **only** cross-turn memory, not just a model call. A loss here says *the summary*
    matters, not that summarising needs a model. The comparison that separates those two,
    pasting raw history into both prompts, is a follow-up, not this run, and I am recording
    that limitation now rather than discovering it in the writeup.
  - **`no-intent` should be close to free.** Its heuristic replacement is the fallback the model
    path already uses on an unreadable reply: refine whatever is shown, referring to the top
    hit. "That one" almost always means the one at the top.
- **What any outcome does not license.** A lesion that costs nothing means that role is
  overhead *on this task, this catalogue, this shopper, at n=60*. Three of the five bands have
  21, 18 and 21 sessions, so a one-session move is noise and I will not read a mechanism into
  one. And a lesion that costs nothing is still not a reason to keep V3: full V3 already ties
  V1 at triple the cost, so the ablation can only tell us **which** calls to delete, not
  whether the team was worth building.
- **Result so far: the control passed, and it is a finding in its own right.**
  `no-talker` is **identical to full V3 on every number**: satisfied@1 0.683, satisfied@5
  0.967, paired **0 wins, 0 losses, 60 ties at both k**, the same easy/medium/hard split
  (1.000/0.667, 1.000/0.944, 0.905/0.476), and the same retrieval mix **turn for turn** --
  432 turns, 367 composed, 64 text, 1 similar. Not merely the same score: the same behaviour.
  - That validates the apparatus, which is what it was for. Switching off a role that cannot
    reach retrieval changed nothing it should not have changed, so the four lesions that
    follow can be read as lesions rather than as artefacts.
  - It also shows the chain is **deterministic given (target, seed)** even with a concurrent
    branch removed from the graph. Worth knowing before reading any lesion: a difference in
    the runs that follow is the lesion, not decoding noise.
  - And it is the first *within-V3* confirmation of D35, which was established on V2: **the
    talker costs 7.2 model calls and 1,529 tokens per session -- 16% of V3's calls and 11% of
    its tokens -- for exactly zero accuracy.** What it buys is responsiveness (~335 ms to
    first speech against ~2.7 s), which is real, is the only thing it was built to buy, and is
    V2's finding rather than V3's. The reading is unchanged from D35: free responsiveness, and
    nothing else.
- Also worth recording about the run itself: **the first launch died after the control
  finished and before the second lesion started**, on `status=$?` -- `status` is a read-only
  variable in zsh. One lesion's worth of wall clock was lost and no data was. The runner is
  now restartable, skipping any lesion whose output file already exists, and the remaining
  four relaunched at 21:58. Ninth apparatus fault of the milestone, and the second this week
  in the *reporting* of a run rather than in the run.
- **Result, all five lesions, 60 sessions each (finished 03:00 on 2026-11-26):**

  | | satisfied@1 | satisfied@5 | vs full V3 @5 | calls | tokens |
  | --- | --- | --- | --- | --- | --- |
  | V1 (single agent) | 0.733 | 0.967 | n/a | 14.0 | 3,695 |
  | **full V3** | 0.683 | 0.967 | reference | 43.7 | 14,534 |
  | `no-talker` | 0.683 | 0.967 | 0-0 | 36.5 | 13,005 |
  | `no-intent` | **0.733** | 0.967 | 0-0 | 36.4 | 11,943 |
  | `no-preference` | 0.600 | 0.917 | 0-3, p=0.25 | 31.9 | 10,517 |
  | `no-retrieval` | 0.600 | 0.933 | 2-4, p=0.69 | 36.5 | 11,046 |
  | `no-critic` | 0.633 | **0.867** | **0-6, p=0.031** | 28.1 | 8,139 |

- **The answer to "which role does the work" is: the critic, and only the critic.**
  `no-critic` is the one lesion with a significant paired result, 0 wins to 6 at k=5
  (p=0.031), the largest point estimate (-0.100), and the only one that also loses to V1
  significantly (0-6, p=0.031). Its loss concentrates where it should: 0-4 on the hard band,
  0-2 on easy, **0-0 on medium**. The role I flagged in the module docstring as "the
  error-amplification risk, in one place" is the one role that pays for itself.
- **My pre-registered prediction about `no-retrieval` was wrong, and that is the most useful
  result here.** I predicted it would tie or beat full V3, on the theory that composing from a
  *retrieved* base is a liability. It **lost**: 2-4 at k=5, 10-15 at k=1, and 0.810 against
  0.905 on the hard band. Not significant (p=0.69), so the honest statement is **no evidence
  that composition-in-situ is a liability, and the point estimate runs the other way.** Which
  means the hard-band deficit in the first V3 run was the retry-base bug (D37) and *not*
  composition inheriting its base's errors. The fix, not the strategy, was the whole story.
  I had the right finding and the wrong mechanism, and only the ablation could separate them.
- **Two of the five roles are free, and together they are a third of the spend.** `no-talker`
  is identical turn for turn (above). `no-intent` is identical at k=5 (0-0) and **nominally
  ahead at k=1** (0.733 against 0.683, 4 paired wins to 1), with the best hard-band @1 of any
  variant measured including V1 (0.524). That is **14.6 model calls per session, 33% of V3's
  total, buying nothing measurable in accuracy.** The talker at least buys responsiveness
  (~335 ms to first speech, D35). The intent agent buys nothing at all: its heuristic
  replacement ("if something is shown they are refining, and they mean the one at the top")
  is as good or better.
- **The best configuration measured equals the single agent exactly, at 2.6x the calls.**
  `no-intent` is 0.733 / 0.967, which is V1's 0.733 / 0.967 to three decimals; paired against
  V1 it is **0-0 at k=5 and 5-5 at k=1**. Dead level on both metrics, 36.4 calls against 14.0.
  (Dropping the talker as well should land near 29 calls at the same accuracy, but that
  combination was **not run** and I am not going to report an arithmetic guess as a result.)
- **One more thing worth stating, because it is the anti-pattern in its clearest form.**
  `no-retrieval` uses V1's exact retrieval strategy over 461 turns, **100% `search_text`, zero
  composition**, wrapped in intent, preference and critic. It scores **below V1**: 0.933 /
  0.600 against 0.967 / 0.733, and 3-11 against V1 at k=1 (p=0.057). Same retrieval, three
  extra specialists, worse results. That is the cleanest statement of the cost of
  decomposition this project has produced.
- **The multiplicity caveat, which matters here.** Five lesions x two values of k is ten
  paired tests, and one result at p=0.031 is about what ten tests throw up by chance. The
  expected count below 0.05 under the null is 0.5. Under Bonferroni nothing in this table
  survives. The critic survives on three converging grounds rather than its p-value alone:
  the largest effect, the only lesion that also beats V1's comparison significantly, and a
  band pattern that matches the mechanism. **Treat the critic as the load-bearing role and
  everything else in this table as a direction, not a measurement.** n=60 with 21/18/21 per
  band cannot do better, and saying so is cheaper than discovering it in the writeup.
- What it means / next step: the ablation does **not** rescue V3. Full V3 ties V1 at 3.1x the
  calls; the best lesion ties V1 at 2.6x. The actionable findings are narrower and real:
  **delete the intent agent** (free, possibly harmful), **keep the critic** (the only role that
  earns its place), and treat preference and retrieval as unresolved at this sample size.
  The architectural reading for the report: in a five-role team on this task, **one role did
  the work, one bought latency, one was dead weight, and two could not be told apart from
  noise** -- and the cheapest configuration that matched a single agent still cost 2.6x.

## 2026-11-25: the retry-base fix lands: V3 catches up to the single agent and still does not beat it
- Question: D37 predicted that stopping the retrieval agent composing from the shoe the critic
  just rejected would move the hard band. Does it, and does it change the verdict on H4?
- Setup: identical to the run below except for commit cb6f08d, which adds `_base_item()` (skip
  any rejected shoe when choosing a composition base, fall back to an unrejected shown item,
  then to a fresh text search) and tells the retrieval agent what has been rejected. V3, five
  roles, `qwen3:8b` x4 + `qwen3:1.7b` talker, `--agent-backend ollama`, LLM shopper, dev split,
  20 targets x 3 seeds = 60 sessions, 432 turns. `eval/runs/pilot-dev-v3-fixed.json`, paired on
  (target, seed) against V0, V1, V2 **and the broken V3**, which makes the fix's effect measured
  rather than inferred.
- Result: **the fix did exactly what D37 said it would, and the verdict on H4 does not change.**

  | | V0 | V1 | V2 | V3 broken | **V3 fixed** |
  | --- | --- | --- | --- | --- | --- |
  | satisfied@1 | 0.467 | 0.733 | 0.733 | 0.633 | **0.683** |
  | satisfied@5 | 0.833 | 0.967 | 0.967 | 0.917 | **0.967** |
  | model calls / session | 0 | 14.0 | 14.0 | 45.2 | **43.7** |
  | tokens / session | 0 | 3,695 | 3,611 | 14,698 | **14,534** |

  95% percentile-bootstrap CIs (2000 resamples, seed 17): V3 fixed satisfied@1
  [0.567, 0.800], satisfied@5 [0.917, 1.000].
  - **Paired against the broken V3: k=5, fixed wins 3, broken wins 0, tied 57** (sign test
    p=0.25). Those three are exactly the three hard-band sessions the earlier run lost.
  - **satisfied@5 by band: hard goes 0.762 -> 0.905**, which is V1's number to three decimals.
    Easy and medium were already 1.000 for V1, V2 and V3 alike.
  - **Paired against V1: k=5, 0 wins, 0 losses, tied on all 60.** At k=1, V3 wins 5, V1 wins 8
    (p=0.58). The k=1 gap is no longer distinguishable from noise, and it is no longer a
    deficit anyone should read as a result either way.
  - Paired against V0: k=5 8-0 (p=0.0078), k=1 18-5 (p=0.011). V3 clears the keyword baseline
    decisively, the same margin V1 clears it by.
  - satisfied@1 by band moves in two directions: **hard 0.333 -> 0.476** (V1 0.429, so V3 is
    nominally ahead by one session), **medium 0.833 -> 0.944** (V1 1.000), but **easy
    0.762 -> 0.667** (V1 0.810). Net 6 wins to 3 against the broken run. The easy-band
    regression is 2 sessions on n=21 and I am not reading a mechanism into it.
  - **The composition rate is unchanged: 367 of 432 turns, 85%, against 378 of 440, 86%.** The
    fix did not make V3 compose less. It changed *what it composes from* on the retry path
    only, which is the narrowest possible version of the change and the right one.
- What it means: **the first V3 was broken, and a fixed V3 ties the single agent at 3.1x the
  calls and 3.9x the tokens.** D37 wrote the reading in advance for precisely this outcome, so
  it holds without reinterpretation: the fix is a correctness fix on the D31 precedent, not
  tuning to win, and catching up is not earning your place. H4, that a specialist team helps
  most where satisfying shoes are scarce, stays **refuted on the dev split**: V3 does not beat
  V1 on any band at k=5, and the one place it is nominally ahead (hard, k=1) is a single
  session.
  - The error-propagation finding below survives intact and is in fact sharpened. 85% of turns
    still compose, so V3 still refines within whatever neighbourhood turn 1 found; the fix only
    stops the *critic's* rejection being ignored. What it tells us is that three sessions'
    worth of V3's deficit was one bug, and the rest of the gap is the architecture.
  - Both V3 numbers stay on the record. The broken one is the honest first measurement and the
    fixed one is what the architecture does when it works; reporting only the second would hide
    that a five-role team has five places for a defect like this to live, and that it took a
    pilot plus a span attribute that did not exist to find one of them.
- Next step: the **ablation**: which of the five roles does the work. D36 and D37 both point at
  it, and it is now the only question left that could change what V3 means. A V3 latency run
  with the scripted shopper is also still owed; this run cannot report latency, because the
  machine thermally throttled and slept during the run below and these two runs must stay
  comparable.

## 2026-11-25: V3 is worse than the single agent, at 3.2x the calls, and worse where it was supposed to help
- Question: does a specialist team beat a single agent? It is the first variant whose agents
  reach the retrieval decision, and the first that can use S1 composition at all.
- Setup: V3 (intent, preference, retrieval, critic, talker), `--agent-backend ollama`, LLM
  shopper, dev split, 20 targets x 3 seeds = 60 sessions, 440 turns. Thinker `qwen3:8b` for
  four roles, talker `qwen3:1.7b`. `eval/runs/pilot-dev-v3.json`, paired on (target, seed)
  against `pilot-dev-negation-fixed.json` and `pilot-dev-v2.json`. Commit 7bffbfb.
- Result: **it loses, and it loses on exactly the band H4 says it should win.**

  | | V0 | V1 | V2 | **V3** |
  | --- | --- | --- | --- | --- |
  | satisfied@1 | 0.467 | 0.733 | 0.733 | **0.633** |
  | satisfied@5 | 0.833 | 0.967 | 0.967 | **0.917** |
  | model calls / session | 0 | 14.0 | 14.0 | **45.2** |
  | tokens / session | 0 | 3,695 | 3,611 | **14,698** |

  - Paired V3 vs V1: **k=5: V3 wins 0, V1 wins 3, tied 57. k=1: V3 wins 3, V1 wins 9.**
  - **satisfied@5 by band:** easy and medium are 1.000 for V1, V2 and V3 alike. Hard is
    **V1 0.905, V3 0.762, and V0 is 0.762.** On hard targets the five-agent team scores
    exactly what the keyword pipeline scores.
  - **All three losses are hard targets, and all three have the identical shape:** one
    `search_text` on turn 1, then `search_composed` on every turn after it.
  - Across the whole run, **378 of 440 turns (86%) composed**; on the hard band, 87%.
- What it means: **giving the agent the better retrieval strategy made it worse, and the
  reason is that the strategy was benchmarked under an assumption the agent cannot keep.**
  - The mechanism is error propagation, textbook. After turn 1 the team locks onto its first
    result page and refines *within* it for the rest of the session. On a hard target --
    which is what "hard" means here, a median of 88 satisfying items rather than 1,304 --
    turn 1 often lands in the wrong neighbourhood, and every later turn then refines inside
    the wrong neighbourhood. V1 runs a fresh text search most turns, so each turn is a fresh
    chance to land in the right region. **V3's specialists make it better at exploiting and
    worse at recovering.**
  - **M1's S1 result does not transfer, and this is the subtle part.** The alpha sweep
    measured composition from *known-good* base items and found it roughly doubled both
    baselines. Composing from a *retrieved* base is a different operation with a different
    failure mode: it inherits whatever the base got wrong. "S1 doubles performance" was
    always conditional on the base being right, and nothing in M1 said so because nothing in
    M1 could get it wrong.
  - This is MAST's failure taxonomy and Cognition's argument arriving together, measured on
    our own task: more specialists, more cost, less recovery.
- Defect found in the reading, not yet fixed: **on a critic retry the retrieval agent can
  compose from the very shoe the critic just rejected.** `refers_to` is computed once in the
  intent node and never updated, and `_run_tool` falls back to it when the model omits an
  item id; the rejected list is passed as `exclude`, so the bad shoe cannot come *back*, but
  the search still starts *from* it. True by construction; **not yet confirmed in a run,
  because `tool.search_composed` did not record its base item.** That attribute now exists
  (and is tested), so the next run can show the mechanism rather than having it inferred
  from code. The current V3 number stays on the record as the miss either way, on the D15
  and D31 precedent.
- Also worth recording about the run itself: the machine hit **'Thermal Emergency Sleep' at
  15:54** under three resident models and slept ~31 minutes. `time.perf_counter()` on macOS
  halts during sleep so no span absorbed it, but the stretch before it was thermally
  throttled. Accuracy is unaffected; it is one more reason latency comes from a dedicated
  scripted run. I also gave three successively wrong completion estimates from a counter
  that only printed every 25 sessions -- now every 5, with elapsed and an estimate.

## 2026-11-24: V2 ties V1 on all 60 sessions, and does not deliver its own premise
- Question: does a talker-reasoner split buy anything over a single agent? (V2's first real
  measurement; it had 4 smoke sessions and no metrics, which breaks the eval-first rule.)
- Setup: V2, `--agent-backend ollama`, LLM shopper, dev split, 20 targets x 3 seeds = 60
  sessions, 421 turns. Talker `qwen3:1.7b`, reasoner `qwen3:8b`, shopper
  `llama3.2-vision:11b`. `eval/runs/pilot-dev-v2.json`, paired on (target, seed) against
  `eval/runs/pilot-dev-negation-fixed.json`. Commit ba65a5c.
- Result:

  | | V0 | V1 | V2 |
  | --- | --- | --- | --- |
  | satisfied@1 | 0.467 | 0.733 | **0.733** |
  | satisfied@5 | 0.833 | 0.967 | **0.967** |
  | model calls / session | 0 | 14.0 | 14.0 |
  | tokens / session | 0 | 3,695 | 3,611 |
  | abandoned | 20% | 25% | 25% |

  - **Paired, V2 vs V1: 0 wins, 0 losses, 60 ties, at k=1 and at k=5.** Not approximately
    equal. Equal.
  - **The result sequences are identical in 60 of 60 sessions, and so are the shopper's
    utterances.** V2 really ran its talker (421 `v2_talk` calls) and really spoke different
    words (V1 describes results it has seen, V2 restates the request before searching), but
    the *retrieval* decisions its reasoner made were V1's, every turn, every session. The
    shopper therefore saw the same shoes and said the same things, and the sessions are the
    same session twice.
  - Against the baseline V2 wins as V1 does: paired 8-0 at k=5, 19-3 at k=1.
  - **The premise fails: the speak-before-show gap is a median of 1 ms**, mean 22 ms,
    quartiles 1/1/2, with **87% of turns (368/421) under 20 ms**. The earlier 149 ms read
    came from a 16-turn smoke run.
  - **And the fan-out is not the reason. Concurrency measured 1.75x** (25,386 ms of model
    work in 14,309 ms elapsed), so the two halves genuinely overlapped. The talker simply
    takes ~1,700 ms in-graph against **211 ms standalone**, about an eighth of its own
    speed, because two models sharing one GPU each get a slice of it.
- What it means: **two findings, and the second is the one worth publishing.**
  1. **A talker-reasoner split cannot change accuracy, by construction.** The talker never
     touches retrieval, so V2 is V1 plus a second voice. This is Google's capability-ceiling
     prediction in its sharpest possible form: not "adding agents buys little" but, on this
     task, *exactly nothing*: 60 ties out of 60. Blog 1 predicted this before V2 was
     measured; it is now measured.
  2. **A fan-out can be genuinely concurrent and still deliver no earlier word, because
     concurrency is not parallelism when one GPU is shared.** 1.75x overlap and a 1 ms gap
     are not a contradiction: the talker's 211 ms becomes 1,700 ms precisely *because* the
     reasoner is running alongside it. The speed-up the second agent exists to provide is
     eaten by the contention the second agent creates. **On this hardware the architecture
     cannot win**; on separate devices or a hosted endpoint the same code would show a ~1 s
     gap. That is a hardware claim masquerading as an architecture claim, which is exactly
     the kind of thing the multi-agent literature quotes without stating its substrate.
- Caveats: the 7.8 GB shopper is resident throughout, which D32 showed collapses this gap;
  this run cannot separate GPU contention from apparatus memory pressure. **Next: the same
  60 sessions with the scripted shopper**, which loads no model at all. If the gap stays
  near zero the cause is contention between the two halves, and if it opens up the apparatus
  was the problem. That is the measurement that decides whether V2 is worth keeping as
  specified, and it is cheap.
- **Ran the control the same day, and finding (2) above does not survive it. See the next
  entry. Finding (1), the 60-of-60 accuracy tie, is unaffected and stands.**

## 2026-11-24: the control, and the eighth measurement fault: it was the apparatus again
- Question: is V2's 1 ms speak-before-show gap caused by its two halves contending for one
  GPU, or by the 7.8 GB simulated shopper resident beside them?
- Setup: the same 60 sessions, same targets, same seeds, `--shopper scripted`, which loads
  no model at all. Everything else unchanged. `eval/runs/pilot-dev-v2-scripted.json`,
  commit 7906415.
- Result: **the apparatus, decisively.**

  | | gap median | mean | IQR | turns under 20 ms | concurrency |
  | --- | --- | --- | --- | --- | --- |
  | LLM shopper resident (7.8 GB) | **0.8 ms** | 22.3 ms | 0.6 to 1.5 | 368/421 (87%) | 1.75x |
  | scripted shopper, no model | **334.9 ms** | 356.2 ms | 283 to 378 | **0/177 (0%)** | 1.71x |

  Concurrency is the same to within noise, so the fan-out behaved identically in both runs.
  The only difference was 7.8 GB of measuring equipment sitting in memory beside a 5.2 GB
  reasoner and a 1.4 GB talker on a 24 GB machine.
- What it means: **V2's premise holds. It speaks about a third of a second before it shows,
  on every single turn**, not a median trend with a tail of failures, but 177 of 177.
  - **The reading I recorded an hour earlier is withdrawn.** I wrote that the fan-out was
    genuinely concurrent yet delivered no earlier word, called it "a hardware result wearing
    an architecture result's clothes", and committed it. It was neither: it was the harness.
    A deployed system contains no simulated shopper, so **335 ms is the honest number and
    1 ms was an artefact of measuring.**
  - The uncomfortable part is that **D32 had already found and named this exact effect**,
    "the apparatus being resident collapses V2's hearing-before-seeing gap", and it still
    caught me, because this time it arrived as a confident architecture conclusion with a
    measured concurrency ratio attached. A number beside a claim makes the claim feel
    checked. The control was listed as the next step and should have run *before* the
    conclusion was written, not after.
  - Methodological rule this earns: **the apparatus must be absent from the measurement it
    distorts.** Accuracy comes from the LLM-shopper run, because a realistic shopper is what
    makes accuracy meaningful; latency comes from the scripted run, because the realistic
    shopper is what makes latency meaningless. Neither run can report both.
  - Eighth measurement fault of M2, and the first where the faulty reading had already been
    committed and reported before the control ran.

## 2026-11-23: the shopper that invented no products and moved the goalposts instead
- Question: `mistral:7b` is Apache-2.0 and 3.7 GB lighter than the vision shopper, and a
  genuinely different family. Can it be the simulated shopper? (The reversal D32 named.)
- Setup: `mistral:7b` (4.4 GB, Apache-2.0) behind the unchanged `Shopper` protocol and the
  unchanged prompts. 4 dev targets, 1 seed, V0, temperature 0.7 with a per-session Ollama
  seed. Compared against the 60 V0 sessions of `eval/runs/pilot-dev-negation-fixed.json`
  (`llama3.2-vision:11b`). Commit 4c8c8bc.
- Result: better on every cheap metric and fatally worse on the one that needs transcripts.
  - 0 unparseable replies (0.0% fell back to the script), 0/4 sessions ended on a false
    accept, ~1.0 s per reaction against the vision model's ~3 s, 9,095 tokens over 25 turns.
  - **Zero invented products.** Every utterance is grounded in attributes. The failure that
    disqualified `llama3.2:3b` (D32) is entirely absent.
  - **40% of turns (10/25, 2/4 sessions) asked for a closure the hidden target does not
    have, against 2.1% (9/434) for `llama3.2-vision:11b`.** A 19x difference. All four
    sessions converged on asking for a zipper whatever the target was, including one whose
    target is a *pull-on* boot: "I think I might need something with a zipper instead".
  - Abandoned 50% (2/4) against the incumbent's 20% (12/60); the same looping, visible as
    seven of eight turns rephrasing "do you have anything with a zipper".
- What it means: **a shopper that redefines its own target is worse for this experiment than
  one that hallucinates a brand, because it fails silently.** An invented product shows up
  immediately as an abandoned session and a zero; invented *constraints* leave every obvious
  metric looking healthy while satisfied@k quietly measures the system against a moving
  goal, marking V0 wrong for returning the shoe it was asked for. This is the fifth
  measurement fault of M2 and the first that would have survived the dashboard. Rejected
  (D34), incumbent stays. Worth one attempt before paying 7.8 GB forever: the prompt hands
  the shopper a list of attributes and never says *do not ask for anything outside it*.

## 2026-11-23: a talker that thought for 71 seconds, and the tag that could not say so
- Question: which Apache-2.0 model can replace `qwen2.5:3b` as V2's talker (D33)?
- Setup: `experiments/talker_candidates.py`. Six real utterances from the pilot transcripts
  against the unchanged `TALKER_PROMPT`, temperature 0. Bars fixed before running: p50
  <= 500 ms, zero invented specifics, one sentence. Candidates `qwen2.5:3b` (incumbent),
  `mistral:7b`, `qwen3:4b`. Commit 4c8c8bc.
- Result:

  | model | p50 | invented | multi-sentence | licence |
  | --- | --- | --- | --- | --- |
  | `qwen2.5:3b` | **330 ms** | 0 | 1 | Qwen Research, the problem |
  | `mistral:7b` | 689 ms | 0 | 2 | Apache-2.0 |
  | `qwen3:4b` | **71,285 ms** | 0 | 0 | Apache-2.0 |

  Then `qwen3:1.7b` was pulled (1.4 GB, approved) and the bars had to be fixed before it
  could be read. It cleared both *enforced* bars at 306 ms while duplicating **every one of
  six replies**: "I'm looking for leather heels for women. You asked for leather heels for
  women." Three bars were declared in the docstring and only two were applied in the
  verdict. The duplication was also invited: the prompt said *"Repeat back what they asked
  for in your own words"* directly beneath its own *"one sentence"* rule. Removing that line
  is a prompt fix that applies to every candidate equally, so all were re-run:

  | model | p50 | invented | over one sentence | licence | verdict |
  | --- | --- | --- | --- | --- | --- |
  | **`qwen3:1.7b`** | **211 ms** | 0 | **0/6** | **Apache-2.0** | **PASS** |
  | `qwen2.5:3b` | 292 ms | 0 | 1/6 | Qwen Research | pass, but worse |
  | `mistral:7b` | 618 ms | 0 | 0/6 | Apache-2.0 | slow |

  - Ollama's `qwen3:4b` tag now serves **Qwen3-4B-Thinking-2507**, whose chat template has
    **no `/no_think` branch**: it ends every prompt with a literal `<think>`, so the
    request's `think: false` has nothing to switch off. `qwen3:8b`, the April hybrid the
    reasoner uses, does honour the flag, so "qwen3" alone says nothing about whether a tag
    thinks, and `ollama show --template | grep -i think` is the check.
  - **The first run of this experiment scored `qwen3:4b` at 2 invented specifics and 6
    multi-sentence replies. Both were my measurement.** The template opened the reasoning
    block, so the response came back carrying only a *closing* tag, and `strip_thinking`
    matched neither a `<think>...</think>` pair nor a leading `<think>`. The monologue was
    scored as the reply. Fixed and tested (`tests/test_llm.py`); with the fix the model is
    the best-mannered of the three on content.
- What it means: **D33 landed, and the licence-clean model is also the better one**, at 211 ms
  against the incumbent's 292 ms, and no reply over one sentence against one in six. The
  last divergence from hard constraint 1 is closed at no cost in quality, which is the
  outcome the decision assumed without evidence and now has some.
  - **The experiment was wrong twice before the models were.** First `strip_thinking` scored
    a monologue as a reply; then three bars were declared and two enforced, so a model that
    said everything twice passed. Both were found by reading the printed replies, not the
    verdict line. Sixth and seventh measurement faults of M2.
  - **The invention detector is a regex, not a judge**, and it shows: the *incumbent* said
    "I see something with a buckle closure here!", a claim to have seen results that do not
    exist yet, which is precisely what criterion 2 exists to catch, and scored zero,
    because the pattern looks for brands, materials and counts. Reported as a known limit
    rather than patched into looking thorough. `qwen3:1.7b` has a milder version: it renders
    "in suede" as "something soft and comfortable", dropping the stated attribute for a
    paraphrase. Harmless to retrieval, since the reasoner builds the query, but it is the
    talker's words that get spoken aloud.
  - **The swap moves V2's premise, and the premise is still not safe.** Smoke-run through
    the harness on real models (V2, `--agent-backend ollama`, LLM shopper, 2 sessions,
    16 turns): under the apparatus pressure D32 measured, with the 7.8 GB shopper resident
    beside the system, the hearing-before-seeing gap goes from **0.8 ms to a median
    149 ms**. But **7 of 16 turns still speak and show together**, and the talker takes
    **1,700 ms in-graph against 211 ms alone**: ~220 tokens in 1.7 s is about 8 tokens/s
    from a 1.7B model, a tenth of its standalone rate. Three models resident
    (7.8 + 5.2 + 1.4 GB) contend for one GPU, so **the fast half cannot be fast while the
    slow half is computing**. That is a structural cost of a local fan-out and it belongs in
    the write-up, but 16 turns is a smoke run, not a measurement. Next: measure the gap
    properly with the shopper resident and not, which separates GPU contention from
    apparatus memory pressure.
  - Operational note worth more than it looks: **"qwen3" does not tell you whether a tag
    reasons.** `qwen3:4b` is a Thinking-2507 checkpoint; `qwen3:1.7b` and `qwen3:8b` are
    April hybrids that honour `think: false`. The check is
    `ollama show <tag> --template | grep -i think`. A `/no_think` branch means the flag
    works, and its absence means the reasoning is the model.

## 2026-11-23: a smaller shopper, and two licences that were never checked
- Question: can the shopper's 7.8 GB vision model be replaced by a 2 GB text model, freeing
  memory for the system under test?
- Setup: `llama3.2:3b` pulled (2.0 GB) and swapped in behind the unchanged `Shopper`
  protocol and the unchanged prompts. 2 dev targets, 1 seed, V0.
  `eval/runs/shopper-swap.json`.
- Result:
  - **Rejected on behaviour (D32).** satisfied@5 fell to **0.000** with **100% abandoned**.
    Qualitatively worse than the number: it ignored the target's attributes and shopped for
    real-world products instead -- *"I'm looking for the Adidas Stan Smith sneakers"*,
    *"those new Air Max sneakers that I've been seeing everywhere"* -- against a prompt that
    explicitly forbids brands, then gave up after 2 turns and 1 turn respectively. The
    target wanted men's leather lace-up sneakers; the shopper never said leather or lace-up.
  - The motive was sound and is still measured: with the 11b resident, V2's gap between
    hearing and seeing collapses from a median 358 ms to 0.8 ms. The apparatus is
    physically crowding the system under test. But a shopper that shops for a shoe the
    catalogue does not contain measures nothing at all.
  - **Third instance of the same lesson**: a smaller model is not a cheaper version of a
    larger one. `qwen2.5:3b` for V1's reasoner (D26), the STT checkpoint ranking (D24), and
    now this. Worth treating as a prior rather than rediscovering it a fourth time.
  - **Two licences had never been checked, which is a process failure rather than a
    finding.** `docs/licenses.md` still said "To verify" for `qwen3:8b` and had no entry at
    all for the shopper or the talker, while all three have been in use for days and D26
    and D28 were marked Agreed on top of them. Now recorded: `qwen3:8b` is **Apache-2.0**
    (all six Qwen3 dense sizes are); `llama3.2-vision:11b` is the **Llama 3.2 Community
    License**, source-available with an acceptable-use policy and distribution duties that
    do not attach to us because we redistribute nothing.
  - **And one is a real problem: `qwen2.5:3b`, V2's talker, is under the Qwen Research
    License, not open source, research and evaluation only.** Qwen's own blog names 3B and
    72B as the two exceptions to Qwen2.5's Apache-2.0. Nothing is breached today, since this
    is research, but hard constraint 1 says open-source by default.
    It costs nothing to fix: every Qwen3 size is Apache-2.0 and the reasoner is already
    `qwen3:8b`. D33.
- What it means / next step: the memory problem is unsolved and gets worse at V3, which
  fans out to five agents. `mistral:7b` is the better candidate -- Apache-2.0, ~4.1 GB,
  genuinely a different family -- and needs a download plus a behavioural check against the
  same prompt. The talker licence swap (D33) needs the same.

## 2026-11-23: the talker was never slow -- the graph import and the apparatus were
- Question: why does a 3b talker take two seconds inside V2 when it should take a few
  hundred milliseconds?
- Setup: Ollama's own `load_duration` / `prompt_eval_duration` / `eval_duration` on the
  real `TALKER_PROMPT`; then the same call under V2's actual conditions; then V2
  instrumented per graph node. Talker `qwen2.5:3b`, reasoner `qwen3:8b`.
- Result:
  - **The talker in isolation is 147 ms steady state** -- 60 ms load, 9 ms prompt eval
    over 145 tokens, 73 ms generating 9 tokens. The first call pays 651 ms of model load.
    So the model was never the problem.
  - **Concurrent with the reasoner it is still fast**: 179 ms when issued first, 276 ms
    when issued second, against a reasoner taking 1,943 ms and 522 ms respectively. Ollama
    runs two *different* models together without trouble.
  - **Cause 1, fixed: ~800 ms of `langgraph` import inside turn one.** The import sits in
    the lazily-built `graph` property, so the first turn of every fresh architecture paid
    it. Instrumenting the node showed it entering at **+727 ms** before doing any work.
    This is the CLIP encoder cold start again, in a new place, and it gets the same
    remedy: `warm()` on V1 and V2, called by the harness and the API beside
    `tools.warm()`. First `Speak` of a session fell from **1,376 ms to 437 ms**.
  - **Cause 2, not fixed and not ours: the evaluation apparatus is competing for memory.**
    With two models resident, V2 behaves as designed -- `Speak` at 437-955 ms and a median
    **358 ms** before the grid follows. Through the harness, which also holds the shopper's
    `llama3.2-vision:11b` (7.8 GB), the gap collapses to **0.8 ms** again and the talker
    returns to ~2.1 s. Three models in 24 GB is the binding constraint, and the apparatus
    is one of the three.
  - Ruled out along the way: CLIP search holding the GIL against the talker's thread. Six
    searches take 69 ms in total and the talker is unaffected.
  - Harness, after the fix: V2 time to first event **2,144 ms** against V1's 2,900 ms, wall
    18,438 ms against 23,716 ms, **1.68x** model concurrency against V1's 1.00x.
- What it means / next step: H3's mechanism is real and demonstrated -- 358 ms of hearing
  before seeing, on a machine not also running the examiner. The apparatus perturbing the
  system is the second time this has bitten, after the tracer charged the shopper's
  thinking to V0: first it distorted the attribution, now it distorts the thing itself. The
  cheap fix is a smaller different-family shopper -- `llama3.2:3b` is ~2 GB against 7.8 GB
  and uses no vision weights V2 needs the memory for -- which would free ~5.8 GB. Needs a
  download, so it needs asking.

## 2026-11-23: the rollup learns that time is not a straight line
- Question: what should latency attribution mean when branches run at once?
- Setup: `Tracer.covered_time()` merges span intervals; `rollup()` reports elapsed and
  summed separately. Verified on V2 against real models, 2 dev targets, 4 sessions.
- Result:
  - **Elapsed and summed are now separate numbers.** `model_time_s` is the wall clock with
    at least one model call in flight; `model_work_s` is the sum, which is what a hosted
    API would bill. `overhead_s` subtracts the **union of model and tool spans together**,
    not the two unions added -- in a fan-out one branch's model call can overlap another's
    tool call, and adding them charges the overlap twice and drives overhead negative one
    layer along.
  - **Identical for every linear turn**, so no pre-V2 number moves. All 29 existing
    tracing tests passed unchanged, which is the check that matters.
  - **It immediately overturned a conclusion drawn hours earlier.** V2 measures **1.63x
    model concurrency**. I had recorded that Ollama serialises the two branches; it does
    not, because the models differ. That claim was only ever derivable from a number the
    broken rollup made impossible to see.
  - V2 against V1 on this smoke: wall 16,994 ms against 27,904 ms, time to first event
    1,997 ms against 3,031 ms, overhead 109 ms against 808 ms.
  - A `model_concurrency` ratio now prints beside every variant, so "fully serialised
    (1.00x)" or "1.63x concurrency" travels with the latency numbers rather than being
    assumed.
- What it means / next step: three faults of this family are now fixed -- startup spans,
  apparatus spans, concurrent spans -- and each was the same mistake in a new execution
  shape: the rollup assuming elapsed time equals summed time. V3 fans out wider and will
  be the next shape to test it. The open question V2 leaves is why a 3b talker takes two
  seconds when it should take a few hundred milliseconds.

## 2026-11-23: V2 is built, and its premise does not hold on this hardware
- Question: does splitting the turn into a fast talker and a slow reasoner cut time to
  first response (H3)?
- Setup: `src/shoesearch/agents/v2_talker_reasoner.py`, a LangGraph fan-out with both
  nodes edged from START, streamed with `astream(stream_mode="updates")`. Talker
  `qwen2.5:3b`, reasoner `qwen3:8b`, shopper `llama3.2-vision:11b`. Smoke: 2 dev targets,
  V1 and V2, 4 sessions, 32 turns. `eval/runs/v2-smoke.json`.
- Result:
  - **The design works; LangGraph cooperates.** Settled first by
    `experiments/langgraph_parallel_emission.py`, against a pre-stated kill criterion:
    `astream` emits **per node, not per superstep** -- the fast branch's update arrives
    **799 ms** before the slow one, and the parallel graph totals 1,005 ms against 1,200 ms
    sequential. Also found that `StateGraph(dict)` makes the whole state one `LastValue`
    channel, so two concurrent writers raise `InvalidUpdateError`; a `TypedDict` with
    **disjoint keys per node** is required, which is load-bearing rather than tidiness.
  - **But the talker is not fast in practice, so H3 is not supported.** Per-turn gaps
    between `Speak` and `ShowResults`: **2 ms, 318 ms, 1 ms, 2 ms**. The talker finishes at
    essentially the same moment as the reasoner. Two causes, both infrastructural: Ollama
    answers one request at a time, so the second request simply queues; and three resident
    models (`qwen3:8b` 5.2 GB + `qwen2.5:3b` 1.9 GB + the shopper's 7.8 GB) do not sit
    comfortably in 24 GB, so a talker call can pay a model load. The architecture doc named
    "two models in memory" as V2's main risk; this is that risk arriving.
  - **V2 is not faster than V1 once V1 is measured cleanly.** In this run V2's time to
    first event is 2,844 ms against V1's 5,739 ms -- but V1 measured 2,662 ms in the clean
    pilot, so its number here is inflated by the same model thrash V2 introduced. Like for
    like, V2 ~= V1 on time to first response. Token cost is slightly lower (4,270 against
    4,466 per session) since one of the two calls is on a 3b model.
  - **A measurement fault, the third of this family: `rollup()` is wrong under genuine
    concurrency.** V2 reports model time **37,466 ms against a wall time of 24,237 ms**.
    Span durations are summed as though sequential, so concurrent branches double-count,
    and `overhead_s = wall - model - tool` goes negative and is clamped to **0.0 ms**. The
    framework-overhead number D13 rests on is therefore meaningless for any fan-out
    variant. Not fixed. Startup spans and apparatus spans were the first two of this
    family; the pattern is that every new execution shape breaks an assumption the rollup
    makes about time being a straight line.
- **Correction, same day, after fixing the rollup.** The claim above that Ollama
  serialises the two branches was wrong, and it was wrong because the broken rollup could
  not have shown otherwise. With elapsed-versus-summed model time now separated, V2
  measures **1.63x concurrency** (27,449 ms of model work over 16,868 ms elapsed): the two
  branches genuinely overlap. Ollama is serving two *different* models at once. So
  serialisation is not the reason the talker fails to speak early -- the reason is simply
  that the talker takes about as long as the reasoner, ~2 s, on a 3b model that should be
  far quicker. Model load per call is the remaining suspect, unmeasured.
- What it means / next step: the rollup had to be fixed before anything here could be
  read, which is the lesson rather than an aside -- the first version of this entry drew a
  confident conclusion from a number that could only ever have been 1.0. Still open: why a
  3b talker takes two seconds. The rollup fix also has to land before V3, which fans out
  wider.

## 2026-11-23: pilot re-run on a baseline that understands negation
- Question: how much of V1's measured advantage was V0 being broken?
- Setup: identical to the 2026-11-20 re-run: 120 sessions, 20 dev targets, 3 seeds, LLM
  shopper, V1 on `qwen3:8b`, with D31 the only change. 855 turns. Commit `451b8d9`.
  `eval/runs/pilot-dev-negation-fixed.json`.
- Result:
  - **V0 improved and the gap narrowed, in the predicted direction and by a predicted
    amount.** satisfied@5: V0 **0.800 -> 0.833**, V1 unchanged at 0.967, so the gap fell
    from +0.167 to **+0.133** and the paired count from **10-0 to 8-0**. At k=1 the gap
    fell +0.317 -> +0.267 (paired 22-3 -> 19-3); at k=10, +0.100 -> +0.083 (6-0 -> 5-0).
  - **V1 is identical at all three k**, which is the internal check worth naming: the fix
    was in V0 only, so anything moving in V1 would have meant the comparison was not
    controlled.
  - **The conclusion survives.** V0 still does not beat V1 once at k=5 or k=10 over 60
    paired sessions; a sign test on 8-0 gives p ~ 0.008. What changed is the size of the
    claim, not its direction.
  - Marginally, the intervals touch again: V0 0.833 [0.733, 0.917] against V1 0.967
    [0.917, 1.000]. As before, the paired reading is the one with power, and quoting the
    marginal intervals alone would call this inconclusive.
  - Band ordering holds, and hard is still hardest for both (V0 0.762, V1 0.905). The
    easy/medium inversion also persists, so that cut still does not separate.
  - Costs: V0 time to first event 35.5 ms (was 24.5), V1 unchanged at ~2.7 s. The 11 ms
    is not the negation pass, which is linear in words and runs once per turn; V0's whole
    session wall time moved 182 -> 277 ms, so this is machine noise at a scale 1/75th of
    V1's and not worth chasing.
  - Shopper unchanged in character: 267,876 tokens over 855 turns, **0 unparseable
    replies**, 0 false accepts, 27 of 120 sessions ended on a repeated utterance.
- What it means / next step: **this is the number to quote.** The earlier 0.800/0.967 was
  an upper bound taken against a baseline that inverted one turn in seven. Roughly a fifth
  of the measured V1 advantage at k=5 was V0 being broken rather than V1 being good. The
  blog post's section 8 figures need replacing before publication. The baseline is now
  stable enough to build V2 against.

## 2026-11-23: V0 understands negation, and it was inverting one turn in seven
- Question: how much does V0's lack of polarity actually cost, and does fixing it hold?
- Setup: `negated_ranges()` in `src/shoesearch/agents/v0_pipeline.py` (D31). Measured by
  re-running `extract_slots` over all 843 turns of `eval/runs/pilot-dev-rebanded.json`,
  with and without the negation pass, so the comparison is on identical utterances.
- Result:
  - **123 of 843 turns (14.6%) extract different slots.** In **81 of those 123** a
    rejected value had been *overwriting* a wanted one -- the slots are single-valued, so
    a negated word does not add noise, it replaces the request.
  - The worst case is unambiguous: **"I'm looking for men's shoes, not women's" extracted
    `gender: Women`.** Twice in the pilot, from different sessions.
  - Others: "a lace-up closure, not elastic gore" gave `material: Lace` + `closure:
    Elastic Gore`, now `closure: Lace up`. "basketball shoes, not oxfords" gave
    `sub_category: Oxfords`, now nothing in that slot.
  - Scope ends at a clause break, `and` or `but`, but **not** at `or`: "not leather or
    suede" must reject both. A sentence mark ends it too.
  - Plain positive utterances are unchanged, pinned by a test.
- What it means / next step: **the pilot's V0 numbers are now stale.** The baseline moved
  on 14.6% of turns in the direction that should make V0 better, so the measured V1
  advantage (satisfied@5 0.967 against 0.800) is an upper bound and the real gap is
  probably smaller. Re-run before any of it is quoted. This is the same shape as the M1
  baseline bug whose fix moved V0 by 5.8x, and the reason to care is the same: a crippled
  baseline flatters every architecture measured against it.

## 2026-11-20: pilot re-run on the re-banded split: H4's shape depends on k
- Question: with difficulty measured in the metric's own terms (D29), does V1's
  advantage hold, and does it widen on hard targets as H4 predicts?
- Setup: as the first pilot, but on the corrected 20-target dev split and the re-banded
  targets. 120 sessions (20 x 3 seeds x 2 variants), 843 turns. Commit `c39af9c`.
  `eval/runs/pilot-dev-rebanded.json`.
- Result:
  - **The headline got stronger, and now holds marginally as well as paired.**
    satisfied@5 V0 **0.800** [0.700, 0.900] against V1 **0.967** [0.917, 1.000], so the
    intervals no longer touch. Paired over 60 sessions: **V1 wins 10, V0 wins 0**, 50
    ties. V0 did not beat V1 once at k=5 or k=10. satisfied@1 is 22-3. The 18-target
    result survived a dev set that changed membership substantially (42 of 60 targets
    moved band), which is worth more than the first run was.
  - **Hard is now the hardest band for both architectures**, which is what the fix was
    for: V0 satisfied@5 easy 0.810 / medium 0.944 / **hard 0.667**; V1 easy 1.000 /
    medium 1.000 / **hard 0.905**. The old banding had hard as the *best*.
  - **But the bands are still not monotonic: medium outscores easy for both.** The
    intervals overlap heavily (V0 easy 0.810 [0.619, 0.952] against medium 0.944
    [0.833, 1.000]) so this may be noise at n=18-21, but the easy/medium cut is not
    demonstrated to separate anything. Only the hard end is doing work.
  - **H4's shape reverses between k=1 and k=5, which is the finding.** The V1-minus-V0
    gap:

    | band | satisfied@1 | satisfied@5 |
    |---|---|---|
    | easy | +0.476 (paired 11/1) | +0.190 (4/0) |
    | medium | +0.444 (8/0) | +0.056 (1/0) |
    | hard | **+0.048 (3/2)** | **+0.238 (5/0)** |

    At k=5 the agent helps most where satisfying shoes are scarce, which is H4's
    predicted shape. At k=1 it barely helps there at all, since 3 wins to 2 over 21 sessions
    is a coin flip, while it dominates on easy and medium. Reading: on hard targets V1
    can lift a satisfying shoe into the top five where V0 cannot, but neither can put
    one at rank 1. On easier targets V1 converts "somewhere in the top ten" into "first".
    **Caveat that must travel with this**: V1 reaches 1.000 on easy and medium at both
    k, so those gaps are ceiling-limited and the k=5 comparison across bands is partly
    measuring headroom rather than difficulty.
  - Latency unchanged: V0 24.5 ms to first event, V1 2,662 ms, 14.0 model calls and
    3,695 tokens per V1 session.
  - Shopper: 265,789 tokens over 843 turns, **0 unparseable replies**, 0 false accepts,
    32 of 120 sessions ended on a repeated utterance. Apparatus excluded as before
    (V0 overhead 1.9 ms).
  - Minor: the remainder goes to the alphabetically first bands, so the split is 7 easy
    / 7 hard / 6 medium rather than a principled choice. Immaterial at this size,
    recorded so it is not rediscovered.
- What it means / next step: H1 holds and is now cleanly separated. H4 is testable and
  gives a k-dependent answer, which is more interesting than a yes and should be stated
  that way in Blog 1 rather than collapsed to one number. The easy/medium cut still does
  not separate; worth seeing whether the held-out 40 do better before trusting
  three-way band comparisons at all.

## 2026-11-20: difficulty re-banded, and the pilot re-scored without re-running it
- Question: can the bands be made to mean the same thing as the metric, and does that
  remove the inversion the pilot exposed?
- Setup: `constraint_matches()` counts the catalogue items satisfying a target's full
  description, by intersecting posting lists rather than 150M `satisfies_all` calls.
  `band_of()` labels fewer-is-harder. `reband()` relabels existing targets in place.
  D29. Existing `eval/targets.json`, 60 targets, re-scored against
  `eval/runs/pilot-dev.json` with no new sessions run.
- Result:
  - **The bands now separate on the right quantity.** Median satisfying items per band:
    easy **1,304** [816, 3181], medium **560** [371, 777], hard **88** [8, 254]. Under
    the old banding those medians were meaningless for this metric.
  - **The two difficulties are near-independent.** Mean neighbour similarity across the
    new bands is 0.841 / 0.862 / 0.830, essentially flat. They were never two views of
    one thing, which is why one could not stand in for the other. **42 of 60 targets
    changed band.**
  - **The inversion is gone for V1.** satisfied@5 by band, same sessions: old labels
    easy 0.778, medium 0.833, **hard 1.000** (backwards); new labels easy 0.833,
    medium 1.000, **hard 0.733** (right direction). V0 goes from easy 0.611 / medium
    0.500 / hard 0.833 to easy 0.556 / medium 0.762 / hard 0.600. The stark inversion
    is gone, but it is **not monotonic**, and with n=15-21 per band drawn under the old
    split it should not be read as one.
  - **The dev split is 20 targets again**, 7/7/6 across bands.
- What it means / next step: H4 is testable now, but **nothing per-band in the existing
  pilot should be quoted**. Those sessions were drawn under the old 18-target split and
  re-sorted into uneven groups; the headline V0-versus-V1 comparison is unaffected
  (it is paired per target and does not use bands), but the per-band rows need a fresh
  pilot on the new split before they mean anything.

## 2026-11-20: M2 pilot: the first V0-versus-V1 number that means anything
- Question: with both halves real, does the single agent beat the conventional pipeline,
  and what does it cost?
- Setup: `eval/run_harness.py --split dev --seeds 3 --variants V0,V1 --shopper llm
  --agent-backend ollama`. 108 sessions (18 dev targets x 3 seeds x 2 variants), 764
  turns. Shopper `llama3.2-vision:11b` at temperature 0.7 with the session seed (D28);
  V1 `qwen3:8b` greedy (D26); retrieval Marqo-FashionCLIP, top_k 10, max 8 turns.
  Commit `29c0999`. Run file `eval/runs/pilot-dev.json`.
- Result:
  - **V1 beats V0 on retrieval quality, and the paired test is what shows it.** The
    marginal intervals merely touch, at satisfied@5 V0 0.648 [0.519, 0.778] against V1
    0.870 [0.778, 0.944], but the sessions are paired on (target, seed) and reading
    them that way is both correct and far stronger: **V1 wins 13, V0 wins 1, 40 ties**
    (sign test p ~ 0.002). satisfied@1 17-3, satisfied@10 12-1. Quoting the overlapping
    intervals alone would have understated a real effect.
  - **It costs ~100x in latency.** Time to first event, median: V0 **26 ms**, V1
    **2,677 ms**. V1 spends 14.6 model calls and 3,863 tokens per session. Still inside
    the 8 s budget, but this is the trade H3 is about, and it is now measured rather
    than assumed.
  - **The advantage is not negation handling.** Obvious hypothesis, since the shopper
    negates constantly and V0 mishandles it; tested and **rejected**. Where V0 received
    a corrupting negation (n=38): 0.684 -> 0.868. Where it received none (n=16): 0.562
    -> 0.875. The gap is *wider* without negations. Whatever V1 is adding, that is not
    it.
  - **The difficulty banding is inverted for the metric we actually report.** V0's
    satisfied@10 is **1.000 on "hard" targets and 0.611 on "easy"** ones; V1 is 1.000
    against 0.944. Bands are near-duplicate density, which makes a crowded neighbourhood
    *harder* to single one shoe out of, but **easier** to satisfy a description from,
    because more shoes match it. The banding was designed for exact-item difficulty and
    is anti-correlated with satisfied@k. H4 ("V3 helps on hard targets but not easy
    ones") rests on this banding and cannot be tested until the bands mean the same
    thing as the metric.
  - **exact-item@k is 0.000 across all 108 sessions**, at every k. M1 predicted this
    from the catalogue; it now holds at full scale and with a real shopper.
  - **Negation is common, not a curiosity.** 246 of 764 turns (32.2%) carry a negation,
    and **188 (24.6%) put a catalogue value inside it**, which V0 takes as a positive
    constraint: "I'm looking for leather, not deerskin" extracts `material: Deerskin`.
    Roughly one turn in four. The scripted shopper produced zero.
  - Shopper, as apparatus: 242,612 tokens over 764 turns, **1 unparseable reply
    (0.1%)**, 0 false accepts, 27 of 108 sessions ended on a repeated utterance (down
    from 4 of 6 before sampling was enabled). Apparatus time is excluded from the
    architecture rollups: V0 overhead 2.0 ms, V1 44.4 ms.
  - **The dev split holds 18 targets, not the 20 the protocol specifies.**
    `split_dev_held_out` computes `dev_count // len(bands)` = `20 // 3` = 6 per band,
    and the remainder is silently dropped. Not fixed in this run; fixing it changes
    which targets are dev, so it should happen before the first held-out run, not after.
- What it means / next step: H1 has a first answer: the agent is better and slower, by
  measured amounts. Three things to settle before the number goes in Blog 1: rebband the
  targets so difficulty means the same thing as the metric; restore the 20-target dev
  split; and find what V1 is actually doing better, since the obvious explanation is
  ruled out. The negation defect is now worth fixing on its own evidence.

## 2026-11-20: V0 reads words inside a negation as positive constraints
- Question: what does the LLM shopper surface that the scripted one could not?
- Setup: the D28 smoke transcripts, `eval/runs/smoke-llm.json`, V0, dev targets, seed 17.
  Found by reading the sessions rather than the aggregates.
- Result:
  - **"I'm looking for mesh, not leather or satin" returns leather.** V0's reply went
    from `Mesh Lace up Heel` to `Leather Lace up Heel`. The negated word was extracted
    as a constraint and *overwrote* the one the shopper actually wanted. The next turn,
    "I'm looking for sneakers, not boots", changed nothing at all. `extract_slots` has
    no notion of polarity: it matches vocabulary against a word span (D25) and nothing
    looks at what precedes the span.
  - **"mesh sneakers, preferably with a low heel" loses the sneakers.** It extracted
    `material: Mesh` and `sub_category: Heel`, dropping the shape word entirely. Same
    family as the recorded `Flat`/`Athletic` gap: a sub-category whose name is an
    ordinary English word, matched inside a phrase that was modifying something else.
  - **Six of eight turns in another session changed nothing.** The shopper asked for a
    higher heel, a block heel, a pointed toe, a strap, a low heel; V0 replied "Here are
    10 options for black Leather Buckle Heel" to every one. That part is the deliberate,
    already-recorded V0 weakness (no slot matched, so the query stands) but this is
    the first time it has been visible as a transcript rather than as a sentence in a
    design note.
- What it means / next step: the negation bug is new and is **not** the deliberate
  weakness; a pipeline that silently inverts a stated constraint is worse than one that
  ignores it, because the shopper cannot tell. Not fixed. Worth measuring before
  fixing, as D25's alternative was: count how many turns of a full pilot contain a
  negation at all, since the scripted shopper produced exactly zero and this may be
  rarer than it looks. The scripted shopper could never have found any of this.

## 2026-11-20: the LLM shopper runs, and it was charging its own thinking to V0
- Question: can the harness be driven by a model from a different family (D8), and does
  a V0-versus-V1 number mean anything once both halves are real?
- Setup: `LLMShopper` in `eval/shopper.py`, `llama3.2-vision:11b` through Ollama, behind
  the unchanged `Shopper` protocol. V1 thinking with `qwen3:8b` (D26) via a new
  `--agent-backend ollama`. Smoke runs of 2 and 3 dev targets, 1 seed, `--limit`,
  commit after `9cc6976`. Both models resident at once (5.2 + 7.8 GB of 24 GB); no
  swap thrash observed.
- Result:
  - **It produces what the scripted shopper cannot.** "I'm looking for something a bit
    more formal", "a bit of a block heel", "a heel strap", phrases naming no catalogue
    field at all. The scripted shopper can only emit slot values, which is the one thing
    a slot-filling pipeline is good at, so every number it produced flattered V0.
  - **0 unparseable replies in 34 turns.** The forgiving parser earns nothing yet; the
    fallback to the scripted understudy has not fired once outside tests.
  - **The apparatus was being billed to the system.** First run reported V0 at
    `overhead 8769 ms` per session against `tools 392 ms`, and V0 makes no model call at
    all. The shopper's thinking sits *inside* the session span but *between* turn spans,
    so `startup_spans()` could not catch it (it is not a root) and `rollup()` charged it
    to orchestration. Same shape as the 5.6 s encoder warm-up this tracer already had a
    remedy for. Fixed with an `eval.apparatus` span attribute, subtracted like startup,
    and counted at the outermost span only, since summing a nested model call as well
    subtracts the same seconds twice. V0 now reads **overhead 1.7 ms**.
  - **Per turn:** shopper ~1.2 s and ~330 tokens; V1 turn 2.7 s (two `qwen3:8b` calls,
    ~1.2 s each); V0 turn ~22 ms. Time to first event, median: V1 2,681 ms, V0 22 ms.
  - **4 of 6 sessions ended on a repeated utterance**, not on the 8-turn limit. A target
    is described by at most five attributes, so the shopper exhausts what it has to say
    in three or four turns. Repeating leaves the query unchanged, so the session was
    running to the limit looking busy; it now gives up, as the scripted shopper already
    did for the same reason.
- What it means / next step: D28 records the choice. The reveal budget, not the turn
  budget, is what binds, worth knowing before reading anything into "turns to
  satisfied". Next is the pilot proper: 20 dev targets, 3 seeds, p50 and p95. At the
  smoke's rate that is roughly 25 minutes of wall clock for V0 and V1 together.

## 2026-11-20: a spoken turn works end to end, and the real model exposed two fakes
- Question: can a shopper speak to this system and get shoes back, with every part real?
- Setup: `src/shoesearch/api/` (FastAPI, SSE) and `web/` (AudioWorklet capture, results
  grid); `OllamaBackend` behind the existing `ModelRouter`; `qwen3:8b`; STT `medium.en`
  (D24), TTS Kokoro. Driven through the HTTP API with three of the 43 recorded takes,
  replayed as a single session. Seed 17.
- Result:
  - **It works.** "I'm looking for heels for women" -> "in leather" -> "with a zipper",
    each turn transcribed, searched and spoken, with context carried forward:
    `Heels` -> `Heels/Leather` -> `Heels/Leather/Zipper` in the grid.
  - **Model choice is about behaviour, not latency** (D26). Both candidates fit the
    budget: per turn, `qwen3:8b` 480 + 639 ms, `qwen2.5:3b` 353 + 255 ms. But asked to
    refine with "something with a zipper", the 3b model called `search_similar` on the
    first result, **dropping the zipper**, then said it had found "only two shoes" when
    given ten. The 8b model carried the context and added the constraint.
  - **The fake LLM had been hiding a real defect in V1.** The reply prompt was handed
    raw item ids, `"8051306-72, 8013753-3"`, so the model could not see what it had
    found. With a real model it told the shopper *"no specific leather shoes were
    listed"* while the grid beside it showed three leather shoes. `FakeLLM` ignores its
    prompt, so the bug was structurally invisible for as long as V1 was fake. Now
    summarised by brand, material and sub-category.
  - The same prompt also invited third-person narration: replies came back as "The
    shopper found 10 shoes". Fixed; replies now address the shopper directly.
  - **Warm-up, measured at startup:** encoder 9,958 ms, STT 2,910 ms, LLM 2,951 ms, and
    **Kokoro 84,999 ms**, 85 s, far the largest, and all of it outside every turn. Worth
    watching: it is the single thing that makes the server slow to start.
  - Five of 686 brands reached the grid percent-encoded (`L.A.M.B%2E`), because brand is
    read from the image path and the dataset encodes directory names. Fixed at ingest.
  - 11 API tests run with `Live` injected, so the suite still needs no weights, no audio
    device and no Ollama. 246 tests, 2.1 s.
- What it means / next step: the M1 caveat, "V1 runs a literal fake LLM, so no
  V0-versus-V1 number means anything", is now **half** retired. V1 thinks for real; the
  shopper is still scripted, so the comparison still waits on the LLM shopper. Residual
  worth watching before the pilot: with five of ten results summarised, the model still
  generalises to "all" ("all with a zipper"), which is a false-claim vector the harness
  should count rather than the prompt paper over. Next: V1 onto LangGraph (D13), then
  the LLM shopper.

## 2026-11-20: V0 read the same words as two slots, and its false claims went to zero
- Question: "with a lace up" filled `closure: Lace up` **and** `material: Lace` from the
  same two words. How often do slot tables collide, and can it be arbitrated without
  losing the collisions that are correct?
- Setup: exhaustive scan of every cross-table containment in the catalogue vocabulary
  (21 sub-categories, 4 categories, 4 genders, 63 materials, 19 closures); then
  `extract_slots` rewritten to claim word spans, verified against
  `experiments/fuzzy_slot_matching.py` on 400 templated and 30 handwritten queries.
- Result:
  - **Exactly 7 collisions exist in the whole vocabulary**, and they split cleanly:

    | containing value | contains | keep? |
    |---|---|---|
    | `Lace up` (closure) | `Lace` (material) | no, coincidence of spelling |
    | `Ankle Strap` (closure) | `Ankle` (sub-category) | no |
    | `Ankle Wrap` (closure) | `Ankle` (sub-category) | no |
    | `Boat Shoes` (sub-category) | `Shoes` (category) | **yes** |
    | `Crib Shoes` (sub-category) | `Shoes` (category) | **yes** |
    | `Sneakers and Athletic Shoes` | `Shoes` (category) | **yes** |
    | `Prewalker Boots` (sub-category) | `Boots` (category) | **yes** |
  - **The rule is in the data, not in a special case.** In all four keepers the contained
    word is the sub-category's *recorded parent*, checked against the catalogue's 21
    `(sub_category, category)` pairs, where it holds in every instance. So a match now
    claims its span and a shorter overlapping match is dropped, unless it is a category
    the catalogue actually files that sub-category under. All 7 resolve correctly.
  - **V0's false claims on clean templated text: 4.5% -> 0.0%** (400 queries, judged
    against each target item's own attributes). Handwritten: 10.0% -> 6.7%.
  - Turn-weighted slot agreement is unchanged at 0.888, which is the expected shape: the
    spurious `Lace` appeared on *both* sides of that comparison, so it cancelled. Agreement
    measures whether transcription preserved the slots; it cannot see a slot that was
    wrong before anyone spoke. **Correctness and agreement are different things**, and
    only the false-claim measure moved.
- What it means / next step: the "16 turns" estimate for the lace-up bug was the turn
  count, not the damage. The damage was that V0 searched for a material nobody named, on
  every one of them. Found and **not** fixed, a different defect: `Flat` and `Athletic`
  are real sub-categories filed under *Sandals* whose names are ordinary adjectives, so
  "flat ballet shoes for women" yields `category: Shoes` with `sub_category: Flat`, which
  is **unsatisfiable**, since nothing is in both. Now detectable, since the parent map exists.
  2 of 30 handwritten queries, too little to justify a behaviour change yet. Next: V1.

## 2026-11-20: fuzzy slot matching is not needed, because three things were broken
- Question: the STT residual looked like near-misses against a closed vocabulary
  ("in swed" for Suede). Does fuzzy slot matching recover them without inventing slots?
- Setup: new `experiments/fuzzy_slot_matching.py`. Edit distance over space-stripped
  strings at seven thresholds, plus Soundex; recovery measured on the 43 recorded takes,
  false claims on 400 templated and 30 handwritten queries. Kill criteria fixed before
  running: **>= +0.05** turn-weighted recovery, no more false claims than exact matching
  already makes (within a point), reference phrases not contradicted.
- Result: **the answer is no, and finding that out cost three bugs, all in our code.**
  - **V0 could never match nine of its own vocabulary values.** `extract_slots` stripped
    punctuation from the shopper's text but the `Vocabulary` index only lower-cased the
    catalogue's, so "Mid-Calf", "Pull-on", "Slip-On", "T-Strap" and "Full-grain leather"
    were unmatchable. The shopper says **"with a slip-on" -- 17 of 179 turns, the second
    most common phrase in the script -- and V0 extracted no closure at all.** Total cost
    **31 of 179 turns (17.3%) with a perfect transcript.** Invisible until now because
    every measurement compared V0 against V0: the spike scored slots from the transcript
    against slots from the true text, and both sides dropped the same values. Fixed by
    one `slot_key()` that both sides go through; `gender` is now exploded too, so
    "Men;Women" stops being a slot value.
  - **The experiment's own false-positive metric was wrong**, and in the same way: it
    called exact extraction "truth", so fuzzy matching finding `Slippers` for "slipper
    flats" scored as damage when it is simply correct. Re-based on the target item's
    catalogue attributes. Exact matching is now charged by the same rule and makes
    **4.5%** false claims on clean templated text.
  - **The checkpoint spike scored with VAD off**, while D21 made `vad_filter=True`
    mandatory. VAD trims audio before the encoder sees it, so it changes *transcripts*
    and not just silence handling: "in suede" is heard as "in swed" without it and "in
    swivel" with it. Every accuracy number since 2026-11-19 was measured in a
    configuration the system never runs. See the entry below -- it reverses D23.
  - With all three fixed, against production settings (`medium.en`, beam 5, VAD on):

    | matcher | recovered | slot agreement | false claims (templated) |
    |---|---|---|---|
    | exact (V0) | -- | **0.888** | 4.5% |
    | fuzzy @ 0.25 | +0.022 | 0.911 | 4.8% |
    | Soundex | -0.028 | 0.860 | 6.8% |
  - **+0.022 is below the +0.05 bar set before running, so fuzzy matching is dropped.**
    It looked worth +0.061 earlier only because the baseline was depressed by the two
    bugs above. Soundex matches "swed"/"suede", "fox"/"faux" and "less"/"lace", and
    correctly refuses "men"/"women" and "flat"/"flats" -- but it is a net loss.
- What it means / next step: slot agreement went **0.804 -> 0.888 for free**, by fixing a
  matcher rather than adding a mechanism. V0 keeps exact matching. One defect found and
  **not** fixed: "with a lace up" extracts `material: Lace` as well as `closure: Lace up`,
  because nothing arbitrates when two slot tables claim overlapping words -- 16 turns.
  Worth fixing before the pilot, separately. Next: V1 end to end.

## 2026-11-20: real audio overturns D21, and a third of the "errors" were the scorer
- Question: does the synthetic ranking of STT checkpoints survive a real voice (D21)?
- Setup: 43 takes recorded by one speaker (`experiments/record_utterances.py`), 1.87-6.44 s,
  median 3.49 s, covering 179 of 179 spoken turns. Re-scored with
  `whisper_model_choice.py --audio recorded`, nine configurations, then MPS-only after the
  scorer fix. Catalogue `data/catalogue.sqlite`, seed 17.
- Result:
  - **The first run said every configuration had collapsed**: turn-weighted exact fell from
    0.989 (synthetic) to 0.570-0.631, WER from 0.015 to ~0.30. It had not. **`normalise()`
    never expanded contractions.** The reference says "I'm looking for heels for women";
    Whisper writes "I am looking for heels for women", a flawless transcription scored as
    two word errors. 21 of 43 phrase types contain an apostrophe, **60 of 179 turns (33.5%)**.
  - **Synthetic speech hid it perfectly, because the TTS and the STT shared a convention.**
    Kokoro *says* "I'm" as a contraction and Whisper writes it back as "I'm", so reference
    and hypothesis agreed and the omission cost nothing. Only a human speaker separates them.
  - The tell was in the output all along: **all nine configurations missed exactly the same
    phrases.** When every model fails identically, the fault is in the scorer.
  - After expanding contractions on both sides (Whisper's own `EnglishTextNormalizer`
    convention), recorded audio, MPS:

    | config | p50 | p95 | exact | /turn | slots | WER | cat |
    |---|---|---|---|---|---|---|---|
    | `small.en/float16/beam1` | **174.6 ms** | **187.2 ms** | 0.721 | 0.816 | **0.866** | **0.085** | **0** |
    | `medium.en/float16/beam1` | 434.9 ms | 468.0 ms | 0.674 | 0.821 | 0.855 | 0.094 | 1 |
    | `medium.en/float16/beam5` | 505.4 ms | 553.1 ms | 0.698 | 0.827 | 0.855 | 0.090 | 1 |
  - **`medium.en`'s advantage was an artifact of clean audio.** On synthetic speech it beat
    `small.en` 0.989 to 0.955; on a real voice the gap is 0.821 to 0.816, inside noise, while
    `small.en` is **2.5x faster**, has lower WER, and one third of the memory (0.5 GB against
    1.5 GB) on a 24 GB machine that must also hold CLIP, Kokoro and an LLM.
  - **The failure modes differ in kind, and that matters more than the rates.** On the same
    clip, `medium.en` hears "knee high for women" as "knee high for **men**", so slots
    `{sub_category: Knee High, gender: Women}` become `{sub_category: Knee High, gender: Men}`,
    a confident, well-formed, wrong query over the wrong half of the catalogue. `small.en`
    hears "knee hyperman" and extracts **nothing**, so the turn visibly fails and the shopper
    repeats it. A dropped slot is recoverable in conversation; a flipped one is not detectable.
  - **Latency replicated exactly.** `medium.en` 434.9 ms p50 against 427 ms on synthetic; the
    fixed 30 s encoder window is flat again (151/174/176/177 ms for `small.en` at 1/3/10/25 s).
    Only the accuracy half of D21 moved, which is what the synthetic caveat predicted.
  - **VAD still suppresses every hallucination**, 4 of 4 MPS configurations, both digital
    silence and a real room-noise floor.
  - Added a **slot-agreement metric** using V0's own `extract_slots`, not a copy: the share of
    turns where the transcript yields the same slots as the shopper's words. Exact match was
    always a proxy; nothing downstream compares strings to the script.
  - **The agreed D21 bar (exact >= 0.95) is not met by anything**: best is 0.827. The spike
    still prints that failure rather than quietly moving the bar, as D15's did.
- What it means / next step: D21 is superseded by **D23** (`small.en`), and the exact-match
  bar is recorded as a miss rather than retuned. The residual looks mostly recoverable in the
  *slot matcher*, not by a bigger model: "in suede" -> "in swed" (9 turns, the single largest
  error), "pated leather" -> Patent Leather, "fox leather" -> Faux Leather and the known
  "first walker" -> Firstwalker are all near-misses against a known, closed vocabulary that
  V0 currently matches as exact strings. Worth measuring fuzzy slot matching before concluding
  anything about STT quality in the pilot. Caveat on everything above: **one speaker, one room,
  one microphone.** Not a claim about speakers in general.

## 2026-11-19: the recorder, and a silence check that was present but inert
- Question: build the script that gathers real spoken takes, so D21 can stop resting on
  Kokoro's synthetic speech.
- Setup: `experiments/record_utterances.py` over the same 43 phrases, writing 16 kHz mono
  WAVs to `data/recordings/` (gitignored; the takes are personal voice data and never
  leave the machine). `whisper_model_choice.py --audio recorded` scores them. Built-in
  MacBook Pro microphone, device 1 of 4. 231 tests, up from 229.
- Result:
  - The capture path works: 16,005 samples for a 1.00 s take at 16 kHz, float32.
  - **The silence guard was inert, and only measuring found it.** `SILENCE_RMS` was set
    to `1e-3`, a number that looked safely small and was never checked against a
    microphone. Measured on an empty room: **rms 0.0020**, i.e. *above* the threshold, so
    a take with nothing said would have been accepted as speech and sent to the model.
    The check existed, read correctly, and did nothing.
  - Calibrated against both ends rather than re-guessed. Measured over the 43 synthetic
    clips, speech is **rms 0.047** (median; range 0.045-0.051), against a room floor of
    0.0020, a factor of **23**. `SILENCE_RMS` is now **0.01**, the geometric middle:
    ~5x above the room, ~5x below speech. The room now reads as silence (0.0031 < 0.01).
  - The constant is still an assumption about one microphone in one room, so the recorder
    **measures the actual noise floor at startup** and refuses to continue if it sits
    above the threshold, rather than letting a noisy room disable the check again. It
    also reports speech-to-room headroom as a multiple and warns below 5x.
  - Two tests pin it from both sides: an empty room must read as silent, and the
    threshold must sit between `2 x room` and `speech / 2`. Moving the constant now
    breaks a test rather than quietly disabling the guard at one end.
- What it means / next step: this is the third time in two days that a plausible-looking
  constant or claim survived until something measured it: the CPU-only device claim, the
  warm-ups billed as overhead, now a silence threshold below the noise floor. None of the
  three would have been caught by reading the code. The recorder is ready; D21 moves to
  agreed or changes once the takes exist.

## 2026-11-19: the speech module, and warm-ups were being billed as overhead
- Question: build `src/shoesearch/speech/` on the D21 settings, and check the real models
  work through the real interface rather than only inside the spike.
- Setup: `WhisperSTT` (`medium.en`, mps, float16, beam 1, VAD on) and `KokoroTTS`
  (`af_heart`) behind `SpeechToText` and `TextToSpeech` protocols, plus `Microphone` for
  push-to-talk. One `Tracer` shared across both. 229 tests, up from 196.
- Result:
  - **The round trip works.** Kokoro speaks a phrase, Whisper hears it back, three for
    three on "in leather", "I'm looking for ankle boots for women" and "with a zipper".
    STT 416-551 ms, matching the spike's 427 ms. TTS **realtime factor 0.09**: it
    synthesises about 11x faster than the speech plays, so the assistant can start
    talking well before it has finished generating.
  - **Silence costs 4 ms, not 430 ms.** VAD short-circuits before the encoder runs, so
    the push-to-talk failure case is not just safe but nearly free. Worth knowing: it
    means the empty-transcript path can be handled in the turn without a latency penalty.
  - **A live bug, found by adding two more warm spans to a trace that already had one.**
    `Tracer.rollup()` computed `wall_time_s` as the sum of *root* spans and then
    `overhead_s = wall - model - tool`. Warm-ups are root spans by construction, which is
    the whole point of them, and contain no model or tool span, so the entire model load
    was being reported as **orchestration overhead**. Measured on the round trip before
    the fix: `overhead_s` **16.36 s** against 1.92 s of actual model time.
    `demo.py --variant v1 --trace` has been doing this since the encoder warm-up landed
    yesterday, because it builds the tracer and *then* warms: roughly 5.6 s of encoder
    load printed as overhead. The eval harness escaped only by accident of ordering: it
    warms before the per-session tracers exist, so the span went to a `NullTracer`.
  - Fix: `rollup()` separates root INTERNAL spans as **`startup_s`** and excludes them
    from wall time. The test keys on *position*, not on the span name. An INTERNAL span
    inside a turn is still that turn's cost. Same round trip after:
    `startup_s` 13.59 s, `wall_time_s` 2.45 s, `overhead_s` 0.52 s.
  - That remaining 0.52 s is itself the instrument working: all of it is in turn 1, and
    it is `scipy.signal` being imported lazily inside `resample()`. The third lazy-import
    cost this project has found in two days.
- What it means / next step: **orchestration overhead is the number the whole
  architecture comparison rests on** (H3, H6, and the D13 framework-overhead
  subtraction), and for a day it silently included a 5.6 s model load. The pattern is now
  three for three (CLIP encoder, Whisper checkpoint, Kokoro pipeline) so `warm_all()`
  takes anything with a `warm()` method rather than leaving three calls to be remembered
  separately. D22 records that STT and TTS emit MODEL spans without passing through
  `ModelRouter`, and why. Still open: D21 is still measured only on synthetic speech.

## 2026-11-19: STT checkpoint chosen, and the documentation was wrong about the device
- Question: which faster-whisper checkpoint should V1 listen with? M2 says "faster-whisper"
  and nothing more, and the usual advice is written for people transcribing podcasts.
- Setup: M5 Pro 24 GB (5 performance + 10 efficiency cores), faster-whisper 1.2.1,
  CTranslate2 4.9.0, commit after `e5d075d`. Audio synthesised with Kokoro 82M
  (`af_heart`, 24 kHz resampled to 16 kHz, cached under `data/cache/speech-spike`).
  Phrases are the **scripted shopper's own**, generated from all 60 targets by
  `eval/shopper.py`: 43 distinct utterances over 179 spoken turns, 2-9 words,
  **median 5**, most common "in leather" x27. Bars fixed before running: p95 <= 1,000 ms
  (12.5% of the 8 s budget), turn-weighted exact >= 0.95, and zero invented text on
  silence under some setting. `experiments/whisper_model_choice.py`.
- Result:
  - **Nothing on CPU met both bars.** `small.en/int8/beam1` was fast and not accurate
    enough (732 ms p50, exact 0.907); `medium.en/int8/beam1` was accurate and 2.5x over
    budget (**2,521 ms** p50, exact 0.977). That looked like the whole finding.
  - **It was not, because the documentation is wrong about this machine.** The
    faster-whisper README lists only `cpu` and `cuda`, and CTranslate2's docs say
    `device="auto"` always picks CPU, but the installed build prints a startup tip
    offering an experimental Metal backend. Measured, `device="mps"` is **5.9x faster**
    on `medium.en` (2,521 -> **427 ms** p50) and 4.2x on `small.en` (732 -> 173 ms).
    The spike had hardcoded `device="cpu"` with a comment citing the README; the tip in
    its own log output is what caught it.

    | config | p50 | p95 | exact | by turn | WER |
    |---|---|---|---|---|---|
    | `small.en/mps/float16/beam1` | 173 ms | 185 ms | 0.907 | 0.955 | 0.035 |
    | **`medium.en/mps/float16/beam1`** | **427 ms** | **463 ms** | **0.953** | **0.989** | **0.015** |
    | `medium.en/mps/float16/beam5` | 507 ms | 563 ms | 0.953 | 0.989 | 0.015 |
    | `medium.en/cpu/int8/beam1` | 2,521 ms | 2,582 ms | 0.977 | 0.994 | 0.005 |

  - **The 30-second window is real, and it is the reason the model choice matters.**
    The same words padded with silence to 1 s, 3 s, 10 s and 25 s cost 426 / 442 / 442 /
    442 ms on `medium.en/mps`. **25x the audio for 4% more time**: Whisper's encoder
    takes a fixed 3000-frame mel window, so at our median 1.88 s clip the encoder is
    nearly the whole cost and the decoder is rounding error. That is why `small.en` is
    2.5x faster rather than marginally faster: it is a 12-layer d=768 encoder against
    24-layer d=1024, a 3.6x ratio that the measured 2.5x roughly tracks.
  - **Weighting by how often a phrase is said changes the ranking**, and it did so in the
    direction that favours the cheap model. Unweighted, `small.en` scores 0.907 and fails
    the bar; weighted by the 179 spoken turns it scores **0.955** and passes, because its
    failures land on rare phrases ("in mesh" x4, "in faux leather" x2) rather than on
    "in leather" x27. The per-phrase rate was answering a question nobody asked.
  - **One of `medium.en`'s two "errors" is not an error.** It renders "firstwalker" as
    "First Walker", which is what a person says; the solid spelling is a Zappos
    catalogue artifact. Scoring is deliberately left strict so this stays visible,
    because **V0 matches slot values as strings** and will miss a spoken "first walker"
    for the same reason. That is a pilot bug found early, not a transcription problem.
    The genuine misses were "in mesh" -> "in MASH" and "in cork" -> "in Quark".
  - **Every checkpoint invents text on silence, and VAD suppresses all of it.** With
    `vad_filter=False`, two seconds of digital silence produced "You", "." or
    "Thank you." depending on configuration, and a -80 dB noise floor produced
    "Thank you." With `vad_filter=True`, **every** configuration returned nothing, in
    8 of 8 probes. Push-to-talk makes this routine rather than exotic: releasing the key
    early hands the model exactly this input.
  - `int8_float16` on MPS resolves to plain `float16`, and CTranslate2 says so in a warning,
    and the timings confirm it at 426 ms against 427 ms. Quoted as corroboration that the
    harness measures what it claims to.
  - Model load is **0.8-1.3 s**, and the first transcription after a load is slower than
    the rest. The same shape as the CLIP encoder (2026-11-19, above), so STT needs the
    same `warm()` treatment at startup rather than inside the shopper's first turn.
- What it means / next step: **D21 proposed: `medium.en`, `device="mps"`,
  `compute_type="float16"`, `beam_size=1`, `vad_filter=True`.** 427 ms p50 is 5.3% of the
  8 s budget, and the accuracy gap to the best CPU configuration is one word, "cork", in
  one phrase spoken once in 179 turns, not worth 2.1 seconds. `beam_size=5` buys nothing
  here (identical accuracy, +80 ms), which is what short utterances predict.
  **Caveat that gates the decision: this is synthetic speech.** Kokoro is cleaner than any
  microphone, so these accuracy numbers are a floor on the error, not an estimate of it.
  D21 stays proposed until the same 43 phrases are measured on recorded audio. MPS also
  puts STT on the same device as CLIP and Ollama; within a turn they run in sequence, so
  no contention was measured, but a streaming or barge-in design (D9 stretch) would
  revisit that.

## 2026-11-19: the cold start is gone, and it was three costs rather than one
- Question: remove the 5 s first-search cost carried into M2 from M1, and show it gone in
  a trace. Every first-turn latency number in the M2 pilot is distorted until it is.
- Setup: M5 Pro 24 GB, MPS, fp32, fashion checkpoint (Marqo-FashionCLIP), 50,066 vectors.
  `tools.warm()` called at startup by `shoesearch.demo` and `eval/run_harness.py`;
  `--no-warm` keeps the old behaviour for comparison. 196 tests.
- Result:
  - **It was never one cost.** Measured separately: building `ClipEncoder` and moving
    weights to MPS **6,859 ms**; the first encode at a given token-tensor shape **30-100
    ms**, because MPS compiles a kernel per shape; every later encode at that shape
    **5-8 ms**. Constructing the encoder alone would have left the second cost inside the
    shopper's first turn, so `warm()` runs one throwaway query as well as building.
  - **Per-shape, not per-process.** `n=1` first call 98 ms then 7.5 ms; `n=3` first 32 ms
    then 8.1 ms; `n=5` first 104 ms then 11.0 ms; back to `n=3` 7.0 ms. So the warm-up
    only helps the shape it used. An online turn always encodes exactly one string, so
    warming at `n=1` covers every shopper turn completely. `search_many` (offline eval)
    pays once per new batch size and is deliberately left alone.
  - **Before and after, same trace view.** First `tool.search_text`: **5,880 ms** with
    `--no-warm`, **22.8 ms** warmed, about 258x. The load now appears as its own
    `encoder.warm` root span of 5,612 ms, outside every turn.
  - **Visible, not merely absent.** The span is the point: without it, a warmed run and a
    run where the encoder never loaded look identical from inside a turn. A test pins
    this, and another pins that `encoder.warm` ends before `tool.search_text` starts.
  - A residual remains and is recorded rather than rounded away: the first search after
    warming is **22.8 ms** against **7.7 ms** steady. That is first touch of the 100 MB
    vector array, not the encoder. Against an 8 s budget it is not worth chasing.
- What it means / next step: first-turn latency in the M2 pilot now measures the system
  rather than a model loading. The M1 caveat that "the first search of a process costs
  5 s" is retired. Next M2 item: faster-whisper STT and an open TTS voice.

## 2026-11-19: D13 confirmed, and the spike found the tracer is wrong under fan-out
- Question: confirm or drop LangGraph for V1 to V4 before building on it (D13). Four
  sub-questions from the M2 checklist: version, licence, Ollama streaming, tracing hooks,
  plus framework overhead against the M1 span baseline.
- Setup: `experiments/langgraph_overhead.py` and `experiments/tracing_under_fanout.py`, langgraph 1.2.23 +
  langchain-core 1.8.3, Python 3.12.13, added as an optional `spike` extra so main
  dependencies stay clean until the decision lands. Overhead measured with `FakeLLM` and
  in-memory `StubTools` so that model and retrieval time go to ~0 and a turn is almost
  entirely orchestration: 40 sessions x 3 turns per variant, 3 warm-up sessions discarded,
  same prompts, same parser, same router, same tools for both. Commit: this one.
- Result:
  - **Licence clean.** MIT, 32 MB over 34 packages, every one permissive, read from each
    installed `METADATA` rather than a web page. `langgraph-api` (Elastic-2.0) is **not**
    in the tree. `langsmith` arrives transitively; verified inert by default
    (`tracing_is_enabled()` False, needs an env var *and* an API key) and pinned off anyway.
  - **Router chokepoint holds.** Graph nodes call `ModelRouter.complete` directly. No
    LangChain model object is involved, so D10's span, the token count and the future spend
    cap all survive. A chunked backend behind the router works unchanged, which is the shape
    the real Ollama backend takes.
  - **Overhead is negligible in absolute terms: +0.80 ms per turn** (p50; p95 +0.87 ms),
    against an 8 s budget to results = **0.010%**. Graph compilation is 0.4 ms once per
    process. Span count identical at 13 per session, so nothing is hidden.
  - **The multiplier is not worth quoting.** The same runs reported 36.6x and 55.5x on
    repeats, because the plain-Python baseline is 15-23 microseconds and the ratio is
    denominator noise. The absolute delta is stable at ~0.80 ms. Quote the millisecond.
  - **The real find: the M1 tracer is silently wrong under fan-out.** A V3-shaped graph
    (orchestrator to four concurrent specialists) parented only **1 of 4** agent spans to
    the turn span. True in *both* modes: sync nodes (LangGraph ran them on 4 OS threads)
    and async nodes (1 thread, interleaved at await points). So it is not a threading bug:
    a single explicit parent stack cannot survive concurrency of any kind. The spans still
    appear; only the tree is wrong, which is the failure mode that would have quietly
    falsified H3, H6 and the D13 overhead subtraction itself.
  - **The remedy is proven, not just proposed.** A per-branch tracer view, with its own stack,
    a shared span list and seeded at an explicit parent, gives **4 of 4** in both modes while
    keeping the concurrency win (54-64 ms wall against 200 ms serial, ~3.4x). Recorded as
    D20.
  - A probe bug worth recording: the first async run looked *serial* (221 ms vs 200 ms) and
    correctly parented. Both were artifacts of `time.sleep` inside an async node blocking
    the event loop. With `await asyncio.sleep` the async path is concurrent and fails
    parentage exactly like the sync path. The apparent PASS was the measurement, not the
    system: the fifth time this project's own instrument has been the thing that was wrong.
- What it means / next step: **D13 is confirmed**; build V1 to V4 on LangGraph. D20 (the
  per-branch tracer view) must land **before V2**, not before V1, because V1 is linear and
  unaffected. Re-measure overhead in the M2 pilot once real Ollama calls and streaming are
  in: 0.80 ms is negligible next to a multi-second local model, and that is the comparison
  that will actually be published.

## 2026-11-18: trace spans, and a 5-second cold start they found immediately
- Question: can a turn's latency be attributed to model calls, tool calls and
  orchestration separately (D10)? That subtraction is what CLAUDE.md asks for, what H3
  and H6 rest on, and what the D13 LangGraph spike needs on its first day.
- Setup: own `Span`/`Tracer` in `src/shoesearch/tracing/`, explicit parent stack,
  JSONL sink, OpenTelemetry 1.45.2 export as an optional sink (D19). Instrumented the
  model router, the shared retrieval tools and the harness turn loop. 182 tests.
- Result:
  - **Attribution works.** Harness, dev split, median per session: V1 wall 18.4 ms =
    tools 18.1 ms + model 0.1 ms + overhead 0.2 ms, over 13 spans. The model term is
    near zero only because M1's LLM is fake; the shape is what matters, and with a real
    model the same subtraction gives framework overhead directly.
  - **The trace found a 5-second cold start within minutes of existing.** The first
    `tool.search_text` of a process takes **5,136 ms**; every later one takes **7-8 ms**.
    The cause is the lazily-loaded CLIP text encoder (`cached_property` on
    `TextToImageSearcher`), not retrieval: the index itself loads in 16.9 ms. A 640x
    difference that no aggregate would have shown, because it is one call in a hundred.
  - **This matters for the latency budget.** architecture.md targets a results grid
    within about 8 s. A cold start spends 5 s of that before any model call runs, so the
    encoder must be warmed at startup rather than on the shopper's first utterance.
    Logged as work for M2, when the real latency targets get calibrated.
  - Parents are explicit rather than taken from `contextvars` (D19). `respond()` is an
    async generator, and a generator resumed from elsewhere sees the consumer's context,
    so OTel-style implicit propagation could misparent exactly the spans the latency
    results depend on. The OTel export replays the recorded tree instead, and a test
    asserts the exported parents match the recorded ones.
- What it means / next step: M1 is complete, stretch included. The cold-start fix and
  the LLM shopper are the first two M2 items; both now have a measurement to show they
  worked. Next: warm the encoder, then the M2 LLM shopper.

## 2026-11-18: M1 GO on the agreed bar, and D18 was worth 6x at k=1
- Question: with D17 agreed as the gate and D18 fixed, what does the benchmark actually
  print, and how much did the baseline change?
- Setup: unchanged from the 2026-11-17 go/no-go (2,000 templated + 30 hand-written
  queries, both checkpoints, full 50k, seed 17, numpy backend). Harness on the held-out
  split, 42 sessions per variant. D18 measured by restoring the old rule in-process.
- Result:
  - **`M1 GO/NO-GO DECISION (D17): GO`** is now printed by `eval/recall_benchmark.py`.
    Both D17 checks pass: hand-written attribute precision@10 = 0.677 (bar 0.65), and
    recall@50 at **17.4% of the oracle ceiling** (bar 15%). D15's NO-GO is still printed
    above it with its "bar exceeds the ceiling" warning, as the recorded miss.
  - Retrieval numbers are **unchanged** from 2026-11-17, as they must be: D17 moved the
    bar, D18 touched only V0's dialogue policy, and neither is in the retrieval path.
    The re-run reproducing them exactly is the check that this is true.
  - **D18 was worth far more than expected.** V0 on all 60 targets, scripted shopper,
    old rule versus new:

    | satisfied@k | pre-D18 | post-D18 | change |
    |---|---|---|---|
    | @1  | 0.083 | 0.483 | **+0.400 (5.8x)** |
    | @5  | 0.367 | 0.717 | +0.350 |
    | @10 | 0.517 | 0.783 | +0.267 |

    Mean turns identical at 3.0, so this is the same conversation scoring differently,
    not a longer one. Had the agent variants been compared against the old V0, every one
    of them would have looked about six times better at k=1 than it should.
  - Held-out harness, 42 sessions each: V0 satisfied@1 **0.476 [0.333, 0.619]**, @5 0.690
    [0.548, 0.810]; V1 satisfied@1 **0.262 [0.119, 0.405]**, @5 0.476 [0.333, 0.619].
    V0 leads throughout but **the intervals overlap at every k**, so on this evidence the
    gap is suggestive, not shown. V1's fake LLM makes the comparison meaningless anyway.
  - Exact-item success is no longer identically zero: V0 reached 0.024 at k=5 and k=10,
    i.e. 1 session in 42 surfaced the exact target shoe. Median turns to satisfied is 2
    on held-out against 1 on dev, so refinement does contribute something here.
- What it means / next step: M1 passes its agreed gate and the milestone is complete
  including stretch, bar trace spans. The D18 measurement is the one to carry into the
  write-up: it is a concrete instance of the baseline-fairness problem that makes
  multi-agent comparisons unreliable, found by running the thing rather than reasoning
  about it. Next: trace spans, then the M2 LLM shopper.

## 2026-11-18: eval harness skeleton, and exact-item success is unmeasurable
- Question: does the harness run end-to-end sessions, and can its metrics tell two
  architectures apart? (M1 stretch; the harness is on the never-cut list.)
- Setup: 60 targets sampled by near-duplicate density (mean cosine similarity to the 20
  nearest neighbours), banded easy/medium/hard, split 20 dev / 40 held out, seed 17.
  Scripted shopper, max 8 turns, `top_k = 10`, marqo-fashionclip, numpy backend. V0 and
  V1-with-a-fake-LLM. 18 dev sessions each. `eval/runs/harness-dev.json` (gitignored);
  the target set itself is committed at `eval/targets.json` so runs stay comparable.
- Result:
  - **Exact-item success was 0.000 everywhere: 36 sessions, both variants, every k.**
    This is the honest answer to "did the top k contain that exact SKU" and it is
    useless for comparing architectures. A metric with no resolution cannot test H3, H4
    or H6. Same miscalibration as D15, now in the harness, and corrected the same way.
  - **Added satisfied@k**: did the top k hold *any* shoe matching every attribute the
    target was described by. That is what a shopper accepts -- they came for leather
    ankle boots, not one SKU out of 50,066. It resolves: V0 0.500 / V1 0.111 at k=1,
    V0 0.778 / V1 0.611 at k=5. Exact-item stays reported alongside it, at 0.000.
  - **V0 beats V1 here, and that says nothing about agents.** V1 runs on a deliberately
    literal fake LLM that echoes the latest utterance as the whole query, so it discards
    context that V0's slot filling accumulates. The number is a plumbing check, not
    evidence. Printed with that caveat attached so it cannot be quoted loose.
  - **The scripted shopper used to waste half of every session.** It exhausted its four
    attributes by turn 4 and then repeated "still not quite right, heels" identically to
    the turn limit, leaving V0's query unchanged. It now gives up when it has nothing new
    to say, and `abandoned` is distinct from `satisfied`. Sessions run about 3 turns.
  - **Refinement is not being exercised at this setting**: median turns to satisfied is
    1, i.e. the two-slot opening already returns a fully matching shoe. The catalogue is
    dense enough that "heels for women" contains leather buckle heels in the top 10. The
    scripted shopper is too easy to be interesting, which is the argument for the M2 LLM
    shopper rather than a reason to tune this one.
  - Wide intervals throughout: n=18 per variant on dev. Not a result, a working harness.
- What it means / next step: the skeleton is complete -- target sampler with difficulty
  bands, shopper behind a protocol the LLM version can replace, success@k and turns, and
  a run store that records config with every number. The two lessons worth carrying: a
  hidden-target design needs a lenient success metric next to the strict one on a
  catalogue this redundant, and a scripted shopper measures the floor, not the system.
  Next: trace spans, then the M2 LLM shopper.

## 2026-11-17: S1 embedding composition works, and alpha is 3.0 not 0.5
- Question: does `q = normalize(e_img(base) + alpha * e_txt(feedback))` (S1, D5) act on
  spoken feedback, and what is alpha? The M1 go/no-go left ~125 shoes equally valid for
  one description, so refinement is the mechanism the whole project rests on.
- Setup: 400 base/target pairs mined from the catalogue, differing in exactly one
  attribute (material, closure, toe style or sub-category), stratified 100 per slot,
  seed 17. Feedback is that attribute phrased as a change ("but in suede"). Split 160 dev
  / 240 held-out, stratified by slot; alpha swept on dev, reported once on held-out.
  Both checkpoints. Numbers from `eval/runs/s1-alpha.json` (gitignored).
- Result:
  - **S1 roughly doubles the better baseline.** Held-out constraints@10, the fraction of
    the top 10 satisfying the *whole* refined request: **0.115 [0.093, 0.139]** fashion
    and **0.103 [0.082, 0.124]** generic, against image-only 0.048/0.052 and text-only
    0.034/0.036. Both baselines sit below the lower bound of the S1 interval.
  - **It replaces rather than adds.** new@10 (results carrying the requested attribute)
    rises 0.14 -> 0.45; old@10 (still carrying the attribute being moved away from) falls
    0.68 -> 0.41. A strategy that merely bolted the new attribute on would raise the first
    without moving the second.
  - **alpha = 3.0**, chosen on dev by both checkpoints independently. Large for something
    called a mixing weight, and that is the modality gap: the sum is a step out of the
    image cone, not an interpolation. At alpha >= 40 the row reproduces text-only exactly,
    which is the check that the grid now contains the optimum.
  - Exact-item recall@50 also improves, 0.100 image-only -> 0.142 fashion (21.6% of the
    0.657 oracle ceiling), but it is noisy at this n and was not tuned on.
  - **Two errors in my own first run, both corrected before the numbers above.** (1) The
    alpha grid stopped at 3.0 while every metric was still moving, so the first sweep
    concluded S1 did nothing. (2) Tuning on exact-item recall@10 meant tuning on ~8
    successes across 160 dev pairs; it picked alpha=0.1, which is indistinguishable from
    ignoring the feedback. Tuning moved to constraints@10 (1,600 item judgements, and the
    only metric with an interior optimum). Both the change and the reason are recorded in
    `eval/alpha_sweep.py`, since changing a tuning metric after a run is the same hazard
    as moving a pass bar (D15).
  - H1 again unproven: fashion leads generic on constraints@10 but the intervals overlap.
  - Caveat: single-attribute changes in near-template phrasing. Real feedback is vaguer
    ("less chunky", "something smarter"), and S1 has no way to act on a comparative that
    names no attribute. That is what S2 (LLM rewrite) and the simulated shopper are for.
    Near-synonym pairs (Leather -> Full-grain leather) are filtered out of the set, since
    they would be satisfied by the base item itself.
- What it means / next step: the project's central premise survives its first test --
  spoken refinement moves retrieval toward what was asked for, from a 0.26 ms vector
  operation and no LLM call. This is the baseline S2 and S3 now have to beat, and the
  number V0 to V4 are measured against. Next: eval harness skeleton, then trace spans.

## 2026-11-17: M1 go/no-go, text-to-image recall@k, fashion vs generic CLIP
- Question: can the right shoe be retrieved from a text description at a reasonable
  recall@k, and does a fashion-tuned encoder beat a generic one (H1)?
- Setup: 50,066 images, both checkpoints at 512-d, fp32 on MPS, seed 17.
  `marqo-fashionclip` (`hf-hub:Marqo/marqo-fashionCLIP`) vs the checkpoint it was tuned
  from, `ViT-B-16 / laion2b_s34b_b88k` (D5). 2,000 templated queries (stratified by
  category, 4 slots at the median) and 30 hand-written natural queries. Protocol per D15.
  Encode: 50,066 images in 433 s (115 img/s) and 429 s (117 img/s), 0 failures, 98 MB
  of vectors per model. Numbers below from `eval/runs/m1-gonogo.json` (gitignored).
- Result:
  - **Retrieval works, far above chance.** Attribute precision@10 is 0.207 [0.196, 0.218]
    for generic and 0.204 [0.193, 0.215] for fashion on templated queries, against a
    chance rate of **0.008**: about 26x. On hand-written queries, 0.647 [0.537, 0.753]
    and 0.677 [0.580, 0.777] against chance 0.033: about 20x.
  - **Per-slot precision@10 on natural queries** (fashion / generic): category 1.00/0.97,
    gender 0.93/0.88, sub-category 0.90/0.85, material 0.76/0.83, toe style 0.78/0.76,
    closure 0.70/0.69. The system finds the right *kind* of shoe reliably.
  - **Exact-item recall is low and that is mostly the catalogue, not the retrieval.** A
    median of **125 items satisfy a templated query's constraints equally**. A perfect
    attribute matcher, unable to order within the set it matched, would score only 0.504
    at k=50. Measured: 0.079 [0.068, 0.090] generic, 0.087 [0.076, 0.100] fashion, i.e.
    about **17% of the achievable ceiling** and ~80x the 0.001 chance rate.
  - **The D15 pass bar was miscalibrated, and the FAIL is the bar's fault.** The agreed
    bar was recall@50 >= 0.60; the oracle ceiling is 0.504, so the bar was unreachable in
    principle. Recorded as a miss rather than quietly moved, per D15. The 0.70 attribute
    precision bar was also set without accounting for templated queries imposing four
    simultaneous constraints at once.
  - **H1 is unproven at this sample size.** Fashion leads on exact-item recall at every k
    (0.087 vs 0.079 at 50; 0.025 vs 0.021 at 10) and on hand-written precision, but every
    confidence interval overlaps, and on templated attribute precision the generic model
    is marginally ahead. No meaningful difference demonstrated either way.
  - Caveat: the two query sets are not on one scale. Hand-written constraints list
    synonyms (Leather, Full-grain leather, Nappa, ...) and carry 2 slots at the median,
    so they are deliberately more permissive than the templated set's 4 literal slots.
  - **faiss and torch cannot share this process.** Building a faiss index and then loading
    a CLIP model on MPS segfaults; `OMP: Error #15`, both ship their own libomp. These
    numbers were produced with `SHOESEARCH_RETRIEVAL__BACKEND=numpy`. Exact search over
    50k x 512 costs 0.82 ms against faiss's 0.56 ms, with **identical rankings**. The
    documented workaround (`KMP_DUPLICATE_LIB_OK=TRUE`) is disclaimed as possibly
    producing silently incorrect results, which disqualifies it here. **Resolved the
    same day: numpy is now the default (D16)** and the whole benchmark re-ran on the
    default config with no env override, reproducing every number above exactly.
    0.26 ms per search against a per-turn budget measured in seconds.
- What it means / next step: the go/no-go question as posed ("retrieve *the* right shoe")
  is the wrong question for this catalogue: ~125 shoes are equally valid answers to a
  4-attribute description, which is precisely the ambiguity conversational refinement
  exists to resolve. On the question that can be answered, the retrieval finds the right
  kind of shoe reliably on natural language. Recommend GO with the gate restated against
  the oracle ceiling rather than an absolute recall, and H1 left open.
- Follow-up, same day: the replacement bar is written up as **D17 (proposed)**, natural-
  language attribute precision@10 >= 0.65 as the primary number, and exact-item recall@50
  >= 0.15 *of the oracle ceiling* as the secondary. Measured: 0.677 and **17.4% of the
  ceiling**, so both pass. Stated plainly in the decision log and in the benchmark output:
  this bar was set after seeing the numbers, so it is a regression floor for M2 onwards
  and **not** an independent gate on M1. The D15 bar and its NO-GO still print above it.
  Next: composition strategy S1.

## 2026-11-17: catalogue ingested, and what UT Zappos50K actually contains
- Question: what is in the dataset, and does it support the M1 go/no-go (D15)?
- Setup: `ut-zap50k-images-square.zip` (sha256 `fc86768f4053…`, 137.6 MB) and
  `ut-zap50k-data/meta-data.csv`; ingest via `python -m shoesearch.catalogue.ingest`;
  seed 17. Numbers from the commit that adds this entry.
- Result:
  - **50,066 images, 50,025 metadata rows.** 6 images have no metadata row (kept, flagged
    `has_metadata = 0`); 35 CIDs appear in more than one image file, so the catalogue unit
    is the image, not the product. Ingest takes 2.9 s and the database is 43.7 MB.
  - **Images are 136x136 RGB.** CLIP ViT-B-16 wants 224x224, so every image is upscaled
    about 1.65x. Recorded as a threat to validity for H1 (R4): part of any gap between the
    fashion and generic checkpoints could be upscaling behaviour rather than fashion tuning.
  - **Brand exists only in the directory path**, not in the CSV: 686 brands, 4 categories,
    21 category/sub-category pairs. The CSV keys on `CID` as `product-colour` while files
    are named `product.colour.jpg`; the two need reconciling before they join at all.
  - Attribute fill rates: Category, SubCategory, Gender 100%; Closure 97.2%; Material 94.5%;
    Insole 80.1%; ToeStyle 73.7%; **HeelHeight only 59.9%**.
  - Attributes are multi-valued and semicolon-separated. Raw `Material` has 941 distinct
    strings; exploded into facets it has **63**. "Leather" matches 15,250 items by exact
    string but **23,329** once exploded. Stored both ways: raw for display, exploded in
    `item_facets` for filtering.
- What it means / next step: the templated query set for D15 should be built from the
  fully-populated fields (Category, SubCategory, Gender, Brand) plus exploded facets, and
  must not require HeelHeight, which is missing for 40% of the catalogue. The 136px source
  resolution goes in the threats-to-validity list for any H1 claim. Next: encode speed
  benchmark for both checkpoints, then the full 50k embed.

## 2026-11-17: project started
- Architecture draft v0.1 written (docs/architecture/architecture.md). No experiments yet.
