"""Answer-level eval: pipeline vs decomposition workflow vs ReAct agent.

Each question runs RUNS times per method. A run passes when the final answer contains every
`must_include` fact. Run:  uv run evaluate_agent.py [runs] [normal|hard|all]
"""

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from statistics import mean

from agent import run_agent
from answer import generate_answer
from decompose import run_decompose
from eval_set import EVAL, HARD_EVAL
from models import anthropic_client
from retrieval import retrieve

RUNS = 5

OFF_TOPIC = {
    "q": "What's the best pizza in New Jersey?",
    "expected": [],
    "must_include": ["not cover"],  # "doesn't cover" -> "does not cover" after norm()
}


@dataclass
class RunStats:
    answer: str
    missing: list[str]  # must_include facts not found in the answer
    llm_calls: int
    searches: int
    input_tokens: int
    output_tokens: int
    seconds: float
    queries: list[str] = field(default_factory=list)  # what was searched, for debugging failures

    @property
    def passed(self) -> bool:
        return not self.missing

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens


# ---------- checking answers ----------


def norm(text: str) -> str:
    """Case-insensitive, dash- and contraction-tolerant matching ("don't" -> "do not")."""
    return text.lower().replace("–", "-").replace("—", "-").replace("n't", " not")


def check(answer: str, facts: list[str]) -> list[str]:
    """The facts missing from the answer (empty list = pass)."""
    return [f for f in facts if norm(f) not in norm(answer)]


# ---------- the three methods, one run each ----------


def run_pipeline(question: str, facts: list[str]) -> RunStats:
    start = time.perf_counter()
    answer, usage = generate_answer(question, retrieve(question), anthropic_client())
    return RunStats(
        answer=answer.answer,
        missing=check(answer.answer, facts),
        llm_calls=1,
        searches=1,
        queries=[question],
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        seconds=time.perf_counter() - start,
    )


def run_decomposition(question: str, facts: list[str]) -> RunStats:
    start = time.perf_counter()
    run = run_decompose(question)
    return RunStats(
        answer=run.answer,
        missing=check(run.answer, facts),
        llm_calls=2,
        searches=len(run.sub_questions),
        queries=run.sub_questions,
        input_tokens=run.input_tokens,
        output_tokens=run.output_tokens,
        seconds=time.perf_counter() - start,
    )


def run_agentic(question: str, facts: list[str]) -> RunStats:
    start = time.perf_counter()
    run = run_agent(question, verbose=False)
    return RunStats(
        answer=run.answer,
        missing=check(run.answer, facts) if run.finished else ["<no answer>"],
        llm_calls=run.steps,
        searches=run.searches,
        queries=run.queries,
        input_tokens=run.input_tokens,
        output_tokens=run.output_tokens,
        seconds=time.perf_counter() - start,
    )


def run_agentic_reflect(question: str, facts: list[str]) -> RunStats:
    start = time.perf_counter()
    run = run_agent(question, verbose=False, reflection=True)
    return RunStats(
        answer=run.answer,
        missing=check(run.answer, facts) if run.finished else ["<no answer>"],
        llm_calls=run.steps,
        searches=run.searches,
        queries=run.queries,
        input_tokens=run.input_tokens,
        output_tokens=run.output_tokens,
        seconds=time.perf_counter() - start,
    )


METHODS: dict[str, Callable[[str, list[str]], RunStats]] = {
    "pipeline": run_pipeline,
    "decompose": run_decomposition,
    "agent": run_agentic,
    "agent+refl": run_agentic_reflect,
}


def safe(method: Callable[[str, list[str]], RunStats], question: str, facts: list[str]) -> RunStats:
    """One failed API call shouldn't stop the whole eval: record it as a failed run."""
    try:
        return method(question, facts)
    except Exception as e:  # noqa: BLE001
        return RunStats(f"ERROR: {e}", ["<error>"], 0, 0, 0, 0, 0.0)


# ---------- running and reporting ----------

Results = dict[str, dict[str, list[RunStats]]]  # question -> method -> runs


def run_all(items: list[dict], runs: int) -> Results:
    results: Results = {}
    for n, item in enumerate(items, start=1):
        print(f"[{n}/{len(items)}] {item['q']}", flush=True)
        results[item["q"]] = {
            name: [safe(method, item["q"], item["must_include"]) for _ in range(runs)]
            for name, method in METHODS.items()
        }
    return results


def passes(runs: list[RunStats]) -> int:
    return sum(r.passed for r in runs)


def print_report(results: Results, runs: int) -> None:
    names = list(METHODS)

    print(f"\n{'question':40}" + "".join(f"{n:>11}" for n in names) + "   tokens: " + " / ".join(names))
    for question, by_method in results.items():
        cells = "".join(f"{f'{passes(by_method[n])}/{runs}':>11}" for n in names)
        tokens = " / ".join(f"{mean(r.tokens for r in by_method[n]):,.0f}" for n in names)
        print(f"{question[:40]:40}{cells}   {tokens}")

    print(f"\n{'totals':14}" + "".join(f"{n:>11}" for n in names))
    for label, value in [
        ("pass rate", lambda rs, _: f"{passes(rs) / len(rs):.0%}"),
        (f"all {runs} pass", lambda _, n: f"{sum(passes(q[n]) == runs for q in results.values())}/{len(results)}"),
        ("llm calls", lambda rs, _: f"{mean(r.llm_calls for r in rs):.1f}"),
        ("searches", lambda rs, _: f"{mean(r.searches for r in rs):.1f}"),
        ("tokens", lambda rs, _: f"{mean(r.tokens for r in rs):,.0f}"),
        ("seconds", lambda rs, _: f"{mean(r.seconds for r in rs):.1f}"),
    ]:
        all_runs = {n: [r for q in results.values() for r in q[n]] for n in names}
        print(f"{label:14}" + "".join(f"{value(all_runs[n], n):>11}" for n in names))

    print("\nFailures (first per question and method): real error, or too-strict fact?")
    for question, by_method in results.items():
        for name in names:
            failed = next((r for r in by_method[name] if not r.passed), None)
            if failed:
                print(f"\n✗ {name}: {question}")
                print(f"  missing: {failed.missing}")
                print(f"  queries: {failed.queries}")
                print(f"  answer:  {failed.answer[:300]}")


if __name__ == "__main__":
    args = sys.argv[1:]
    runs = int(args[0]) if args and args[0].isdigit() else RUNS
    which = next((a for a in args if a in ("normal", "hard", "all")), "normal")

    sets = {"normal": [*EVAL, OFF_TOPIC], "hard": HARD_EVAL}
    for name, items in sets.items():
        if which in (name, "all"):
            print(f"\n===== {name} set ({len(items)} questions) =====")
            print_report(run_all(items, runs), runs)
