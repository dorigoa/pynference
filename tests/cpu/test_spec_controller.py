"""The adaptive controller of S34 step 3, on CPU: the cost table it prices a proposal with,
the rule that chooses `k`, and the sleep that stops it proposing on text where proposing is
worthless.

Why each group is here:

* **The cost table** is the part of the sheet's "costanti del passo 1" that is *data*, and a
  number in a table has no test until something checks it is the measured one, monotone, and
  still sane one column past the end (the extrapolation, which is what a k deeper than the
  battery measured is judged on).
* **The rule** is judged against the acceptance the S33 battery measured, through the real
  loop of `_s34_controller_sim`: `k()` is not asked what it believes, it is driven and then
  measured in tokens per decode step, which is the only unit the sheet's bar ("nessun prompt
  sotto 0,97x con il controller") is written in.
* **The sleep** is the part with state in it, and the part plan 3.4 rule 2 is about: a
  counter that stops the drafter must also restart it, must be countable from `k()` alone
  (the engine never reports a cycle that proposed nothing), and must land on the same answer
  on both ranks. The last one is why nothing here reads a clock.
"""
import pytest
from fake_model import GREEDY, FakeModel, FakeTok  # noqa: E402 (sys.path: pytest's rootdir)

from _s34_controller_sim import PROFILES, run  # noqa: E402  the same driver the sim prints
from pynference.engine import Session  # noqa: E402
from pynference.spec import SPEC_COST, SpecController, make_spec, spec_cost  # noqa: E402

# the knobs live on the class, not in the module: they are the controller's own arithmetic, and
# the sim that tuned them reads them off the same place. Imported here as names because three
# of the tests below are about the numbers themselves, not about the object holding them.
WINDOW, TAIL = SpecController.WINDOW, SpecController.TAIL
PRIOR, GAIN_MIN = SpecController.PRIOR, SpecController.GAIN_MIN
LOW_LIMIT, RETRY = SpecController.LOW_LIMIT, SpecController.RETRY

CYCLES = 1200          # the sim's default: enough that a 3% difference is past the sem


def ratios(per_k):
    """Every cycle's tokens-per-decode-step, whatever k produced it."""
    return [v for rows in per_k.values() for v in rows]


# ------------------------------------------------------ the table of measured costs
@pytest.mark.parametrize("drafter", sorted(SPEC_COST))
def test_the_price_of_nothing_is_one_decode_step(drafter):
    """k = 0 is the plain cycle, so its price is 1 by construction: the whole gain formula
    rests on it (`gain = (1 + E[accettati]) / costo`, and a plain cycle is worth exactly 1)."""
    assert spec_cost(drafter, 0) == 1.0


@pytest.mark.parametrize("drafter", sorted(SPEC_COST))
def test_a_longer_proposal_always_costs_more(drafter):
    """Monotone, and strictly so: a row that flattens would make the deepest k free, and the
    controller would run there for every prompt, which is the failure mode of a fixed k=7."""
    row = [spec_cost(drafter, k) for k in range(16)]
    assert all(b > a for a, b in zip(row, row[1:])), row


@pytest.mark.parametrize("drafter", sorted(SPEC_COST))
def test_past_the_measured_columns_the_row_keeps_growing_the_same_way(drafter):
    """The battery stopped at 8 columns; a `--spec-k 12` is priced by continuing the last
    step, so the k stays honest instead of free."""
    row = SPEC_COST[drafter]
    last_step = row[-1] - row[-2]
    for k in (7, 8, 9, 12):
        assert spec_cost(drafter, k) == pytest.approx(row[-1] + (k + 1 - len(row) + 1) * last_step)


def test_the_table_is_the_graph_row_the_profile_measured():
    """These are the numbers of job S34-2's `head step` battery on the captured path, the one
    `--spec mtp` runs on in production: pinned so a re-tune cannot quietly replace a measurement
    with a guess. T = 2..8 of the report's `cost[T]` row."""
    assert SPEC_COST["mtp"][1:9] == (1.00, 1.20, 1.41, 1.70, 2.05, 2.33, 2.60, 2.91)
    # a cycle verifies k + 1 rows, so the price of a k is the column of T = k + 1: k = 3 is the
    # depth the S33 battery ran at, and it costs 1,70 of a decode step, not 1,41 (that is k = 2)
    assert spec_cost("mtp", 3) == 1.70
    assert spec_cost("mtp", 1) == 1.20          # one proposal: 0,20 of a decode step


def test_a_draft_you_cannot_measure_is_an_error_not_a_guess():
    with pytest.raises(ValueError, match="SPEC_COST"):
        spec_cost("gpt-oss", 3)
    with pytest.raises(ValueError, match="drafter"):
        SpecController(3, drafter="gpt-oss")


def test_an_ngram_proposal_is_cheaper_than_the_head_at_every_depth():
    """The n-gram row is the same verify, rollback and samples with a **free** draft: the two
    rows can only differ by the head's own step, and the profile measured that difference at
    0,03 of a decode step per proposal. The bound is the sheet's: with the captured head the
    two drafters are priced within 0,18 of each other at the depths the bench runs at."""
    for k in range(1, 9):
        diff = spec_cost("mtp", k) - spec_cost("ngram", k)
        assert diff == pytest.approx(0.03 * max(k - 1, 0))
        assert (diff > 0) == (k > 1), (k, diff)      # the two rows meet at k = 1: a cycle that
        # verifies two rows was measured paying the same head step on both arms, so the price
        # of the head only starts to separate them from the second proposal on


# ------------------------------------------------------------------- the cold start
def test_a_controller_with_no_history_asks_for_the_cheapest_block():
    """A k one step deeper than the evidence may win (see `_expect`), a k seven deeper must
    not: the first block of a context is the one the controller knows least about, and k = 1
    is also the cheapest thing it can be wrong about."""
    c = SpecController(7)
    assert c.k() == 1
    assert c.tune()["rates"] == [None] * 7 and c.tune()["window"] == 0


def test_it_climbs_one_step_per_cycle_and_stops_where_the_decay_stops_paying():
    """Every accepted proposal is evidence for one position deeper, so a controller that is
    always agreed with climbs one step per cycle, never betting on a depth it has not seen.

    It stops at 3 of a cap of 6, and that is the rule working, not stalling: the position past
    the evidence is judged at the measured acceptance times `TAIL`, and the block is already
    worth ~2,35 tokens per decode step there, so one more proposal (0,7 expected tokens for
    0,35 of a step) cannot pay. `k_max` is a ceiling -- what `verify` can take -- not a target,
    and the sim's `k=1..7` rows say the same thing on real text: on every prompt of the S33
    battery the best fixed k was 2 or 3, never 4 or deeper."""
    c = SpecController(6)
    seen = []
    for _ in range(12):
        k = c.k()
        seen.append(k)
        c.update(k, k)                    # the model agreed with everything
    assert seen[:3] == [1, 2, 3], seen
    assert set(seen[3:]) == {3}, seen
    assert c.gain > 2.0, c.gain


def test_a_worse_drafter_is_asked_for_a_shorter_block():
    """Same code, opposite evidence: everything it is asked for is agreed with until the block
    is three wide, and there the third proposal never is. Two proposals of a block are worth a
    decode step and a half, three are not, so this one settles one step short of the drafter
    that is right all the way down -- the depth of the block follows the text, not the cap."""
    good, bad = SpecController(6), SpecController(6)
    for _ in range(40):
        good.update(good.k(), good.k())
        k = bad.k()
        bad.update(k, min(k, 2))           # the third proposal of a deep block is always refused
    assert good.k() == 3 and bad.k() == 2, (good.k(), bad.k())
    assert bad.tune()["gain"] < good.tune()["gain"]


def test_a_position_nobody_proposed_is_not_a_rejection():
    """The denominator of a position's acceptance is the cycles that **reached** it: a chain cut
    short at position 0 says nothing about position 1, and counting it as a rejection would
    make a controller that chose k = 1 unable to ever earn its way back to k = 2."""
    c = SpecController(4)
    for _ in range(5):
        c.update(1, 1)                    # k = 1, always accepted
    assert c.tune()["rates"][0] == 1.0 and c.tune()["rates"][1] is None
    # ... and the expectation past the evidence is the tail, not zero: 1,0 + 1,0 * 0,7
    assert c.tune()["expect"][1] == pytest.approx(1.0 + TAIL)
    assert c.k() > 1, "an unseen position is estimated, not assumed wrong"


def test_a_cold_controller_starts_from_the_measured_prior():
    """With an empty window the first position is estimated at `PRIOR`, the mean per-proposal
    acceptance of the S33 battery: enough to ask for a block (1,69/1,20 > 1), not enough to
    ask for a deep one."""
    assert SpecController(7).tune()["expect"][0] == pytest.approx(PRIOR)
    assert (1.0 + PRIOR) / spec_cost("mtp", 1) > 1.0
    assert PRIOR == pytest.approx(0.69)


# ------------------------------------------------------------------ the sleep, and its price
def sleep_until_asleep(c, cycles=40):
    """Feed it proposals the model rejects, until the sleep arms.

    It returns with the sleep armed and **no** sleeping cycle spent yet: the retry counter
    advances inside `k()` (the engine never reports a cycle that proposed nothing), so a caller
    that found the sleep by asking would start counting one token late and could not assert
    `RETRY` of anything."""
    for _ in range(cycles):
        k = c.k()
        c.update(k, 0)                      # a proposal the model refused
        if c.tune()["asleep"]:
            return True
    return False


def test_a_drafter_that_is_never_right_stops_being_asked_for_anything():
    """`GAIN_MIN`/`LOW_LIMIT` are the sheet's sleep: `LOW_LIMIT` verifications in a row worth
    less than a plain step, and the loop takes its token-at-a-time branch."""
    c = SpecController(4)
    assert sleep_until_asleep(c)
    assert c.tune()["asleep"] and c.tune()["low"] == LOW_LIMIT
    assert [c.k() for _ in range(20)] == [0] * 20


def test_the_sleep_is_counted_where_the_engine_counts_it():
    """`update` never runs on a cycle that proposed nothing (the engine never reaches the
    drafter), so the sleeping cycles have to advance from inside `k()` -- and a sleeping cycle
    emits exactly one token, which is what makes `RETRY` a number of **tokens**. One proposal
    every `RETRY` tokens, and nothing else."""
    c = SpecController(4)
    sleep_until_asleep(c)
    assert [c.k() for _ in range(RETRY)] == [0] * RETRY
    assert c.k() == 1 and c.tune()["since_try"] == 0     # the retry: the cheapest test there is
    assert [c.k() for _ in range(RETRY)] == [0] * RETRY  # and it does not wake itself up


def test_the_retries_are_what_a_sleep_hears_so_its_evidence_does_not_freeze():
    """A sleep that cannot be contradicted is a switch, not a decision: asleep, the only cycles
    reaching `update` are the retries (one every `RETRY` tokens), and those are what replace the
    evidence that armed it.

    The history here is the pinned arm's -- eight blocks of four proposals, every one of them
    refused, the window of a controller that has just been handed the adaptive rule -- and it is
    what `rates` is still talking about at position 3. One retry is a cycle of one proposal, so
    it takes `WINDOW` of them to push the eight four-wide rejections out of the moving average:
    after exactly that many, position 3 has no denominator left and the controller has nothing
    to believe but what it has been hearing since."""
    c = SpecController(4)
    for _ in range(LOW_LIMIT):
        c.update(4, 0)                    # the arm it took over from: deep blocks, all refused
    assert c.tune()["asleep"] and c.tune()["rates"][3] == 0.0
    retries = 0
    while c.tune()["rates"][3] is not None:
        assert retries < WINDOW, (retries, c.tune()["window"], c.tune()["rates"])
        while c.k() == 0:                 # sleep through the tokens between two retries
            pass
        c.update(1, 0)                    # the retry's own cycle: refused, as the sleep expected
        retries += 1
    assert retries == WINDOW and c.tune()["window"] == WINDOW
    assert c.tune()["asleep"], "32 retries of the same answer do not wake it, and should not"


def test_a_sleep_is_a_sleep_not_a_period():
    """The other half of `RETRY`: if the text improves, the retries find out. Each one adds a
    proposal the model agreed with and drops an old rejection, so within a few of them the
    estimate crosses `GAIN_MIN` again and the drafter is back to work."""
    c = SpecController(4)
    sleep_until_asleep(c)
    for step in range(400):
        k = c.k()
        if k:
            c.update(k, k)                # from here on, everything is agreed with
        if not c.tune()["asleep"]:
            break
    assert not c.tune()["asleep"], "still asleep after 400 tokens of total agreement"
    assert step < 200 and c.k() > 0


def test_pinning_k_turns_the_estimation_and_the_sleep_off():
    """The bench's fixed-k arms must not read the evidence at all, or the table would compare
    an arm against itself: 100 rejected proposals leave k where it was, and `gain` never
    became an estimate."""
    c = SpecController(5, adaptive=False)
    for _ in range(100):
        assert c.k() == 5
        c.update(5, 0)
    assert c.gain == 1.0 and not c.tune()["asleep"] and c.tune()["window"] == 0
    assert c.stats()["blocks"] == 100


# ------------------------------------------------- the bar the sheet asks the rule to clear
@pytest.mark.parametrize("name", sorted(PROFILES))
def test_the_controller_never_drops_a_prompt_under_a_plain_decode_step(name):
    """The sheet's "Fatto quando": nessun prompt sotto 0,97x con il controller. Measured here
    on the acceptance S33 measured, in tokens per decode step, against the plain loop's 1,000:
    the good prompts are far above it, and the two hopeless ones are what the sleep is for
    (without it k = 3 lands at 0,59-0,65)."""
    tot, per_k, asleep, _ = run(PROFILES[name], cycles=CYCLES)
    assert tot >= 0.97, (name, tot, asleep)
    if name in ("hopeless", "broken"):
        assert asleep > 0.7 * CYCLES, (name, asleep)   # without the sleep these two are at 0,59


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_the_estimate_lands_near_the_best_fixed_k(name):
    """The price of not knowing the answer: the rule is measured against the **best** fixed k
    on the same text and the same draws, which it cannot see. 0,95 of it everywhere, and a
    win on the two prompts S33's fixed k = 3 was worst on (chat-it, json-extract)."""
    tot = run(PROFILES[name], cycles=CYCLES)[0]
    best = max(run(PROFILES[name], cycles=CYCLES, forced=k)[0] for k in range(1, 8))
    assert tot >= 0.95 * best, (name, tot, best)


@pytest.mark.parametrize("name", ["chat-it", "chat-en", "hopeless", "broken"])
def test_it_beats_the_fixed_k_3_on_the_prompts_that_fixed_k_3_was_worst_on(name):
    """The point of the whole section: S33 measured k = 3 at x1,16 on chat-it and x1,36 on
    chat-en, two thirds of the cost of a block spent on proposals that text does not confirm,
    and the two last profiles are the same failure taken to the end (a head on a target it does
    not fit, an n-gram on text with nothing to copy). The rule is judged against that arm on the
    same text. On the good prompts it lands on the k the fixed arm already found, so there is
    nothing to win there (see `test_the_estimate_lands_near_the_best_fixed_k`)."""
    tot = run(PROFILES[name], cycles=CYCLES)[0]
    k3 = run(PROFILES[name], cycles=CYCLES, forced=3)[0]
    assert tot > k3, (name, tot, k3)


def test_it_does_not_pay_for_a_depth_the_text_does_not_pay_for():
    """chat-it is the prompt S33's fixed k = 3 was worst on (x1,16): 0,68 / 0,45 / 0,33. The
    third proposal of a block costs 0,21 of a decode step and is right a third of the time, so
    the controller never asks past a couple of them -- a k = 7 arm on this text runs at 0,75."""
    tot, per_k, asleep, _ = run(PROFILES["chat-it"], cycles=CYCLES)
    assert max(per_k) <= 3, per_k
    assert asleep == 0, "worth 1,41 of a decode step: not a prompt to sleep through"


def test_it_asks_for_the_depth_a_good_prompt_pays_for():
    """The mirror case: code-write is right 0,94 / 0,86 / 0,75, where the third proposal is
    worth its 0,21. It settles at 2-3 and never wastes a cycle sleeping."""
    tot, per_k, asleep, _ = run(PROFILES["code-write"], cycles=CYCLES)
    assert asleep == 0 and min(k for k in per_k if k) >= 1
    assert len(per_k[3]) > 0.1 * CYCLES, "the depth the acceptance of position 2 earns"
    assert tot > 1.9, tot


def test_the_ngram_row_moves_the_choice_by_the_price_difference_it_is_worth():
    """The two drafters are priced 0,03 of a decode step apart per proposal (the captured
    head's step), and that is all the difference between the two arms: the same depth
    discipline (nothing asked past what the text confirms), the n-gram a shade deeper and a
    shade faster, by less than the 0,03 that separates their rows per block. The report can
    therefore speak of one controller with two price rows, which is what `SPEC_COST` is."""
    for name in ("chat-it", "code-write"):
        mtp, mtp_ks, _, _ = run(PROFILES[name], drafter="mtp", cycles=CYCLES)
        ng, ng_ks, _, _ = run(PROFILES[name], drafter="ngram", cycles=CYCLES)
        assert max(mtp_ks) == max(ng_ks) <= 3, (name, sorted(mtp_ks), sorted(ng_ks))
        assert -0.02 < ng - mtp < 0.15, (name, mtp, ng)


# ------------------------------------------------------------------- two ranks, and the loop
def test_the_window_never_grows_past_what_it_is_allowed_to():
    """A moving average that never forgets is a controller that stopped listening, and one
    whose window depends on how long the generation ran is a length the two ranks could
    disagree on if any counter ever differed."""
    c = SpecController(3)
    for i in range(3 * WINDOW):
        c.update(2, i % 3)
        assert c.tune()["window"] <= WINDOW, (i, c.tune()["window"])
    assert c.tune()["window"] == WINDOW


def test_the_k_of_a_turn_is_bounded_by_the_cap_the_engine_handed_it():
    """Whatever the evidence says, a block cannot be wider than the cap, because the cap is
    what `verify` can take (contract C13): the rule optimizes inside it, never past it."""
    c = SpecController(2)
    for _ in range(200):
        k = c.k()
        assert 0 <= k <= 2
        c.update(k or 1, 1)


def test_reading_what_it_believes_changes_nothing():
    """`tune()` is what the bench and the GPU battery print, so it must not be able to
    perturb the run it describes -- including the sleep's counters."""
    c = SpecController(4)
    sleep_until_asleep(c)
    before, after = c.tune(), c.tune()
    assert before == after
    assert c.k() == 0                     # still exactly where the read left it


def test_an_always_wrong_drafter_falls_back_to_the_plain_loop_and_still_answers_right():
    """End to end: `k = 0` is not a value `Session._generate_spec` has to know about, it is the
    drafter proposing nothing, which is the token-at-a-time branch the engine already had. The
    text must not change, and the sleeping cycles must really be plain forwards."""
    class AlwaysWrong:
        def begin(self, ids):
            self.ids = list(ids)

        def draft(self, tokens, k):
            return [7] * k                            # FakeModel never agrees with a 7

        def accept(self, ids):
            self.ids = list(ids)

    ids, n = [1, 2, 3], 20
    plain = Session(FakeModel(), FakeTok())
    want = plain.generate(ids, n, dict(GREEDY), {0})

    model = FakeModel()
    s = Session(model, FakeTok(), AlwaysWrong(), SpecController(3))
    out = s.generate(ids, n, dict(GREEDY), {0})
    assert out == want
    # it tried `LOW_LIMIT` times and stopped trying. Not the k the cap allows: with nothing ever
    # agreed with, the estimate never earns a deeper block, so every one of its tries was the
    # cheapest (and the sleep the sheet asks for is all the cheaper for it)
    assert len(model.verify_sizes) == LOW_LIMIT, model.verify_sizes
    assert len(set(model.verify_sizes)) == 1, model.verify_sizes
    assert model.forward_sizes == [len(ids)] + [1] * (n - LOW_LIMIT), model.forward_sizes
    assert s.controller.tune()["asleep"] and s.controller.stats()["accept_rate"] == 0.0


def test_make_spec_hands_the_head_its_price_and_the_ngram_its_own(monkeypatch):
    """The two `--spec` arms of the bench's table are one rule with two price rows, so the
    controller must be told which drafter it is pricing: `--spec-k` sets the ceiling and the
    drafter sets what a proposal costs, and both are decided from the option alone (3.4: the
    two ranks build the same controller from the same arguments)."""
    from pynference.models import gemma4_mtp

    class Head:
        target = None
        tp = None

    monkeypatch.setattr(gemma4_mtp, "load_head",
                        lambda path, target, tp=None: Head())   # no head file on a CPU box

    class Gemma:                            # the shape of a loaded target `make_spec` looks at
        spec_max = 8

        class g:
            arch = "gemma4"

    notes: list[str] = []
    for kind, target in (("mtp", Gemma()), ("ngram", FakeModel())):
        _, c = make_spec(kind, 5, target, notes.append)
        assert c.drafter == kind and c.k_max == 5 and c.adaptive, kind
        assert c.tune()["cost"] == [pytest.approx(spec_cost(kind, k)) for k in range(1, 6)]
    assert notes == [], "the two arms differ in price, not in what they had to say about it"
