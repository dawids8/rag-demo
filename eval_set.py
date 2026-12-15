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
        "expected": [
            "12-promotions#when-promotions-happen",
            "11-performance-reviews#intro",
        ],
        "must_include": ["April", "October", "August", "January"],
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
