"""Unit test for the critic: does reflect() flag a known-bad draft and pass a known-good one?

Run:  uv run test_critic.py
"""

from agent import reflect, search_docs

QUESTION = (
    "I'm an L4 earning $160,000 with 14 months at my level and a rating of 5. "
    "If I'm promoted in April, what will my new salary be at least, and what else do I need?"
)

# What the agent had seen when it failed: the promotion rules, but not the L5 band.
EVIDENCE = [search_docs("promotion increase and requirements")]

# The real failing answer: quotes the "band minimum" rule but never states the L5 minimum.
BAD_DRAFT = (
    "At 8%, your minimum promotion increase is $172,800 ($160,000 x 1.08). A promotion gets a "
    "base increase of 8% to 12%, and if that doesn't reach the new level's band minimum, your "
    "salary is raised to the band minimum instead, whichever is higher "
    "[12-promotions#promotion-increase]. You need 12 months at your level and a rating of 4 or 5 "
    "[12-promotions#requirements]."
)

# A correct answer, as a control: a critic that rejects everything is as useless as one that
# accepts everything.
GOOD_DRAFT = (
    "Your new salary would be at least $180,000: +8-12% gives $172,800-$179,200, which is below "
    "the L5 band minimum of $180,000, so you're raised to the minimum "
    "[12-promotions#promotion-increase] [03-compensation-bands#2026-salary-bands-all-us-locations]. "
    "You meet the 12 months and rating 4-5 requirements, and L5 needs a VP-level sponsor "
    "[12-promotions#requirements]."
)
GOOD_EVIDENCE = EVIDENCE + [search_docs("L5 salary band minimum")]

# The newer failure: claims the handbook lacks the L5 minimum, without ever searching for it.
ABSENCE_DRAFT = (
    "Your minimum new salary is $172,800, or the new level's band minimum if that's higher. "
    "The handbook doesn't give the L5 band minimum, so I can't confirm the exact figure "
    "[12-promotions#promotion-increase]."
)

for label, draft, evidence, want_ok in [
    ("bad draft ", BAD_DRAFT, EVIDENCE, False),
    ("good draft", GOOD_DRAFT, GOOD_EVIDENCE, True),
    ("absence   ", ABSENCE_DRAFT, EVIDENCE, False),
]:
    queries = ["promotion increase and requirements"] + (
        ["L5 salary band minimum"] if want_ok else []
    )
    critique, _ = reflect(QUESTION, draft, evidence, queries)
    verdict = "PASS" if critique.ok == want_ok else "FAIL"
    print(f"{verdict}  {label}: ok={critique.ok} (expected {want_ok})")
    for problem in critique.problems:
        print(f"        - {problem}")
