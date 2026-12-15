# Each item: the question, the chunk ids retrieval should return, and the facts the final
# answer must contain. Choose facts that could go missing (numbers, deciding phrases),
# not words from the question. Matching is case-insensitive, treats "–" as "-" and "n't" as " not".
EVAL = [
    {
        "q": "Do hybrid employees get monthly $50 stipend?",
        "expected": ["10-expenses#remote-equipment"],
        "must_include": ["not eligible"],
    },
    {
        "q": "How many PTO days can I carry over?",
        "expected": ["06-paid-time-off#carryover"],
        "must_include": ["up to 5", "January 1"],
    },
    {
        "q": "What are the remote work stipends and how do I claim them?",
        "expected": [
            "09-remote-work#remote-work-stipends",
            "10-expenses#remote-equipment",
        ],
        "must_include": ["$600", "$50", "receipts", "payroll"],
    },
    {
        "q": "What are the salary ranges (minimum to maximum) for each job level?",
        "expected": ["03-compensation-bands#2026-salary-bands-all-us-locations"],
        "must_include": ["L1", "L6", "$70,000", "$290,000"],
    },
    {
        "q": "How many sick days do I get?",
        "expected": ["07-sick-leave#how-much-sick-leave-you-get"],
        "must_include": ["10 sick days"],
    },
    {
        "q": "Do promotion increases count toward the merit cap?",
        "expected": ["12-promotions#promotion-increase"],
        "must_include": ["not count"],
    },
    {
        "q": "When promotions happen and how they connect to performance reviews?",
        # the link is the promotion requirement (year-end rating of 4 or 5), not review dates
        "expected": [
            "12-promotions#when-promotions-happen",
            "12-promotions#requirements",
        ],
        "must_include": ["April", "October", "4 or 5"],
    },
    {
        "q": "When promotions happen?",
        "expected": ["12-promotions#when-promotions-happen"],
        "must_include": ["April", "October"],
    },
    {
        "q": "When performance reviews happen?",
        "expected": ["11-performance-reviews#intro"],
        "must_include": ["August", "January"],
    },
    {
        "q": "Do fully remote workes need to visit office?",
        "expected": ["09-remote-work#travel-to-the-office"],
        "must_include": ["twice a year"],
    },
    {
        "q": "Where are offices located?",
        "expected": ["01-about-harborline#offices"],
        "must_include": ["Riverton", "Lakeport"],
    },
    # numbers, not rating labels: the labels survived the table bug, the percentages didn't
    {
        "q": "what's recommended increase, and how employees below their band acounts for it?",
        "expected": [
            "04-merit-cycle-2026#merit-guidelines",
            "03-compensation-bands#equity-adjustments",
        ],
        "must_include": ["compa-ratio", "equity adjustment", "band minimum"],
    },
    {
        "q": "What's RSUs for L2 level employees",
        "expected": ["13-equity#intro"],
        "must_include": ["L3"],
    },
    {
        "q": "Do sick days carry over?",
        "expected": ["07-sick-leave#carryover"],
        "must_include": ["not carry over"],
    },
    # trap: exact number — embeddings tend to blur specific figures
    {
        "q": "What's the minimum salary for L4?",
        "expected": ["03-compensation-bands#2026-salary-bands-all-us-locations"],
        "must_include": ["$150,000"],
    },
    # trap: fiscal year (Feb 1) vs calendar year
    {
        "q": "When does the budget year start?",
        "expected": ["01-about-harborline#fiscal-year"],
        "must_include": ["February 1", "January 31"],
    },
]


# Multi-hop questions: a later search depends on what an earlier one found, often with a
# calculation in between. must_include holds facts that only the FINAL hop can produce.
HARD_EVAL = [
    # band midpoint -> compa-ratio 118,000 / 132,500 = 0.89 (below 0.90) -> rating 4 -> 5–6%
    {
        "q": "I'm an L3 earning $118,000 and got a rating of 4. What raise should I expect this cycle?",
        "expected": [
            "03-compensation-bands#2026-salary-bands-all-us-locations",
            "03-compensation-bands#compa-ratio",
            "04-merit-cycle-2026#merit-guidelines",
        ],
        "must_include": ["5–6%"],
    },
    # L2 minimum is $90,000 -> below the band -> equity adjustment, outside the merit budget/cap
    {
        "q": "I'm an L2 making $86,000. What happens to my salary, and does it eat into the merit budget?",
        "expected": [
            "03-compensation-bands#2026-salary-bands-all-us-locations",
            "03-compensation-bands#equity-adjustments",
        ],
        "must_include": ["$90,000", "equity adjustment"],
    },
    # requirements (12 months, rating 4–5, L5 needs a VP sponsor) -> +8–12% = $172,800–$179,200
    # -> below the L5 minimum, so raised to $180,000
    {
        "q": "I'm an L4 earning $160,000 with 14 months at my level and a rating of 5. "
        "If I'm promoted in April, what will my new salary be at least, and what else do I need?",
        "expected": [
            "12-promotions#requirements",
            "12-promotions#promotion-increase",
            "03-compensation-bands#2026-salary-bands-all-us-locations",
        ],
        "must_include": ["$180,000", "VP"],
    },
    # 4 years -> 20 days/year; carry over up to 5 of the 7 -> 25 days available
    {
        "q": "I've worked here 4 years and will have 7 unused PTO days at year end. "
        "How many PTO days will I have available next year?",
        "expected": [
            "06-paid-time-off#how-much-pto-you-get",
            "06-paid-time-off#carryover",
        ],
        "must_include": ["25"],
    },
    # L4 new-hire grant 1,500 RSUs -> 25% vests at the first anniversary -> 375
    {
        "q": "I'm joining as an L4. How many RSUs will vest on my first anniversary?",
        "expected": ["13-equity#new-hire-grants", "13-equity#vesting"],
        "must_include": ["375"],
    },
]
