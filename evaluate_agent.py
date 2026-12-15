"""Answer-level eval: the fixed pipeline vs the ReAct agent, each question run RUNS times.

For every run we record whether the final answer contains all `must_include` facts,
how many LLM calls and searches it took, tokens, and time. Run: uv run evaluate_agent.py [runs]
"""

import sys
import time
from dataclasses import dataclass
from statistics import mean

from agent import run_agent
from answer import generate_answer
from eval_set import EVAL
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
    passed: bool
    missing: list[str]  # must_include facts not found in the answer
    steps: int  # LLM calls
    searches: int
    input_tokens: int
    output_tokens: int
    seconds: float

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens


def norm(text: str) -> str:
    """Case-insensitive, dash- and contraction-tolerant matching ("don't" -> "do not")."""
    return text.lower().replace("–", "-").replace("—", "-").replace("n't", " not")


def check(answer: str, facts: list[str]) -> list[str]:
    """The facts missing from the answer (empty list = pass)."""
    return [f for f in facts if norm(f) not in norm(answer)]


def run_pipeline_once(question: str, facts: list[str]) -> RunStats:
    start = time.perf_counter()
    chunks = retrieve(question)
    answer, usage = generate_answer(question, chunks, anthropic_client())
    missing = check(answer.answer, facts)
    return RunStats(
        answer.answer,
        not missing,
        missing,
        1,
        1,
        usage.input_tokens,
        usage.output_tokens,
        time.perf_counter() - start,
    )


def run_agent_once(question: str, facts: list[str]) -> RunStats:
    start = time.perf_counter()
    run = run_agent(question, verbose=False)
    missing = check(run.answer, facts) if run.finished else ["<no answer>"]
    return RunStats(
        run.answer,
        not missing,
        missing,
        run.steps,
        run.searches,
        run.input_tokens,
        run.output_tokens,
        time.perf_counter() - start,
    )


def safe(fn, question: str, facts: list[str]) -> RunStats:
    """One failed API call shouldn't stop a 160-run eval: record it as a failed run."""
    try:
        return fn(question, facts)
    except Exception as e:  # noqa: BLE001
        return RunStats(f"ERROR: {e}", False, ["<error>"], 0, 0, 0, 0, 0.0)


def main(runs: int) -> None:
    items = [*EVAL, OFF_TOPIC]
    results: list[tuple[str, list[RunStats], list[RunStats]]] = []

    for n, item in enumerate(items, start=1):
        q, facts = item["q"], item["must_include"]
        print(f"[{n}/{len(items)}] {q}", flush=True)
        pipeline = [safe(run_pipeline_once, q, facts) for _ in range(runs)]
        agent = [safe(run_agent_once, q, facts) for _ in range(runs)]
        results.append((q, pipeline, agent))

    def passes(rs: list[RunStats]) -> int:
        return sum(r.passed for r in rs)

    print()
    header = (
        f"{'question':38} {'pipe':>5} {'agent':>5} {'all':>4} {'steps':>5} "
        f"{'srch':>4} {'tokens pipe→agent':>18} {'sec pipe→agent':>15}"
    )
    print(header)
    print("-" * len(header))
    for q, pipe, agent in results:
        print(
            f"{q[:38]:38} {passes(pipe)}/{runs:<3} {passes(agent)}/{runs:<3} "
            f"{'✓' if passes(agent) == runs else '✗':>4} "
            f"{mean(r.steps for r in agent):>5.1f} {mean(r.searches for r in agent):>4.1f} "
            f"{mean(r.tokens for r in pipe):>8,.0f} → {mean(r.tokens for r in agent):<7,.0f} "
            f"{mean(r.seconds for r in pipe):>6.1f} → {mean(r.seconds for r in agent):<6.1f}"
        )

    all_pipe = [r for _, p, _ in results for r in p]
    all_agent = [r for _, _, a in results for r in a]
    print("-" * len(header))
    print(
        f"pass rate      pipeline {passes(all_pipe) / len(all_pipe):.0%}   "
        f"agent {passes(all_agent) / len(all_agent):.0%}"
    )
    print(
        f"all {runs} passed   pipeline {sum(passes(p) == runs for _, p, _ in results)}/{len(results)}"
        f"   agent {sum(passes(a) == runs for _, _, a in results)}/{len(results)} questions"
    )
    print(
        f"avg tokens     pipeline {mean(r.tokens for r in all_pipe):,.0f}   "
        f"agent {mean(r.tokens for r in all_agent):,.0f}"
    )
    print(
        f"avg seconds    pipeline {mean(r.seconds for r in all_pipe):.1f}   "
        f"agent {mean(r.seconds for r in all_agent):.1f}"
    )

    print(
        "\nFailures (first per question and method) — check by hand: real error or too-strict fact?"
    )
    for q, pipe, agent in results:
        for label, rs in (("pipeline", pipe), ("agent", agent)):
            failed = next((r for r in rs if not r.passed), None)
            if failed:
                print(
                    f"\n✗ {label}: {q}\n  missing: {failed.missing}\n  answer:  {failed.answer[:300]}"
                )


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else RUNS)
