EVAL = [
    {
        "q": "Do hybrid employees get monthly $50 stipend?",
        "expected": ["10-expenses#remote-equipment"],
    },
    {
        "q": "How many PTO days can I carry over?",
        "expected": ["06-paid-time-off#carryover"],
    },
    {
        "q": "What are the remote work stipends and how do I claim them?",
        "expected": [
            "09-remote-work#remote-work-stipends",
            "10-expenses#remote-equipment",
        ],
    },
    {
        "q": "What are the salary ranges (minimum to maximum) for each job level?",
        "expected": ["03-compensation-bands#2026-salary-bands-all-us-locations"],
    },
    {
        "q": "How many sick days do I get?",
        "expected": ["07-sick-leave#how-much-sick-leave-you-get"],
    },
    {
        "q": "Do promotion increases count toward the merit cap?",
        "expected": ["12-promotions#promotion-increase"],
    },
    {
        "q": "When promotions happen and how they connect to performance reviews?",
        "expected": [
            "12-promotions#when-promotions-happen",
            "11-performance-reviews#intro",
        ],
    },
    {
        "q": "When promotions happen?",
        "expected": ["12-promotions#when-promotions-happen"],
    },
    {
        "q": "When performance reviews happen?",
        "expected": ["11-performance-reviews#intro"],
    },
    {
        "q": "Do fully remote workes need to visit office?",
        "expected": ["09-remote-work#travel-to-the-office"],
    },
    {"q": "Where are offices located?", "expected": ["01-about-harborline#offices"]},
    {
        "q": "what's recommended increase, and how employees below their band acounts for it?",
        "expected": [
            "04-merit-cycle-2026#merit-guidelines",
            "03-compensation-bands#equity-adjustments",
        ],
    },
    {"q": "What's RSUs for L2 level employees", "expected": ["13-equity#intro"]},
    {"q": "Do sick days carry over?", "expected": ["07-sick-leave#carryover"]},
    # trap: exact number — embeddings tend to blur specific figures
    {
        "q": "What's the minimum salary for L4?",
        "expected": ["03-compensation-bands#2026-salary-bands-all-us-locations"],
    },
    # trap: fiscal year (Feb 1) vs calendar year
    {
        "q": "When does the budget year start?",
        "expected": ["01-about-harborline#fiscal-year"],
    },
]
