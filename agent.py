"""A ReAct agent over the handbook: the model decides when and what to search."""

from dataclasses import dataclass, field

from anthropic.types import MessageParam, ToolParam, ToolResultBlockParam, Usage
from pydantic import BaseModel, ValidationError

from config import LLM_MODEL
from models import anthropic_client
from retrieval import retrieve

TOOLS: list[ToolParam] = [
    {
        "name": "search_docs",
        "description": "Search the Harborline employee handbook. Returns the 5 most relevant "
        "chunks with their ids. Call it once per distinct sub-question.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    }
]

SYSTEM = (
    "Answer questions about the Harborline handbook using only search_docs results. "
    "Before each search, briefly state what you are looking for. "
    "Cite chunk ids in square brackets, e.g. [06-paid-time-off#carryover]. "
    "If the handbook doesn't cover it, say so."
)

MAX_STEPS = 6  # agent LLM calls, including revisions after a critique
MAX_REFLECTIONS = 2  # critic rounds before we accept the draft as is

CRITIC_SYSTEM = (
    "You review a draft answer to a question about an employee handbook. You get the "
    "question, the evidence (the handbook excerpts the author retrieved) and the draft. "
    "Check two things: is every claim supported by the evidence, and does the draft "
    "actually apply every rule it mentions, with the numbers that rule needs (for "
    "example, if it says 'raised to the band minimum', it must state that minimum)? "
    "If the draft says the handbook doesn't contain something, check the searches list: "
    "if no search targeted that fact, that's a problem ('search for X before saying it is "
    "missing'). "
    "List at most 3 concrete, fixable problems, one short sentence each; ignore style. "
    "If there are none, return ok=true with an empty list."
)


@dataclass
class AgentRun:
    answer: str
    finished: bool  # False only when MAX_STEPS ran out before any draft was written
    steps: int  # LLM calls (agent + critic)
    searches: int  # search_docs calls
    input_tokens: int
    output_tokens: int
    reflections: int = 0  # critiques that asked for a revision
    out_of_steps: bool = False  # MAX_STEPS ran out; `answer` is the last (unreviewed) draft
    queries: list[str] = field(default_factory=list)  # every search, in order (the trace)


class Critique(BaseModel):
    ok: bool
    problems: list[str]


def search_docs(query: str) -> str:
    return "\n\n".join(f"[{c.id}]\n{c.text}" for c in retrieve(query))


def run_tool(block, evidence: list[str], queries: list[str]) -> ToolResultBlockParam:
    args = block.input
    query = args.get("query") if isinstance(args, dict) else None

    if not isinstance(query, str):
        return {
            "type": "tool_result",
            "tool_use_id": block.id,
            "is_error": True,
            "content": 'search_docs needs {"query": "<text>"}',
        }

    queries.append(query)
    result = search_docs(query)
    evidence.append(result)  # everything the agent saw, for the critic
    return {"type": "tool_result", "tool_use_id": block.id, "content": result}


def reflect(question: str, draft: str, evidence: list[str], queries: list[str]):
    content = (
        f"<question>\n{question}\n</question>\n\n"
        f"<searches>\n{chr(10).join(queries) or '(none)'}\n</searches>\n\n"
        f"<evidence>\n{chr(10).join(evidence) or '(no searches were made)'}\n</evidence>\n\n"
        f"<draft>\n{draft}\n</draft>"
    )
    try:
        response = anthropic_client().messages.parse(
            model=LLM_MODEL,
            max_tokens=4096,  # room for thinking + the JSON; 1024 cut the JSON off mid-string
            system=CRITIC_SYSTEM,
            messages=[{"role": "user", "content": content}],
            output_format=Critique,
        )
    except ValidationError as e:  # cut-off or malformed JSON: couldn't review, don't block
        print(f"WARNING: critic output unusable ({e.errors()[0]['type']}); accepting the draft")
        return Critique(ok=True, problems=[]), Usage(input_tokens=0, output_tokens=0)

    critique = response.parsed_output or Critique(ok=True, problems=[])  # can't review: don't block
    return critique, response.usage


def run_agent(
    question: str, verbose: bool = True, reflection: bool = False
) -> AgentRun:
    messages: list[MessageParam] = [{"role": "user", "content": question}]
    evidence: list[str] = []
    queries: list[str] = []
    steps = searches = input_tokens = output_tokens = reflections = 0
    last_draft: str | None = None  # never throw away an answer we already have

    for _ in range(MAX_STEPS):
        response = anthropic_client().messages.create(
            model=LLM_MODEL,
            max_tokens=2048,
            system=SYSTEM,
            tools=TOOLS,
            messages=messages,
        )
        steps += 1
        input_tokens += response.usage.input_tokens
        output_tokens += response.usage.output_tokens

        if verbose:
            for block in response.content:
                if block.type == "text":
                    print(f"THOUGHT: {block.text}")
                elif block.type == "tool_use":
                    print(f"ACTION:  {block.name}({block.input})")

        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "tool_use":  # run the searches, then loop again
            tool_results = [
                run_tool(b, evidence, queries) for b in response.content if b.type == "tool_use"
            ]
            searches += len(tool_results)
            messages.append({"role": "user", "content": tool_results})
            continue

        # no tool requested -> this is a draft answer
        draft = "".join(b.text for b in response.content if b.type == "text")
        last_draft = draft
        if not reflection or reflections >= MAX_REFLECTIONS:
            return AgentRun(
                draft, True, steps, searches, input_tokens, output_tokens, reflections,
                queries=queries,
            )

        critique, usage = reflect(question, draft, evidence, queries)
        steps += 1
        input_tokens += usage.input_tokens
        output_tokens += usage.output_tokens
        if critique.ok:
            return AgentRun(
                draft, True, steps, searches, input_tokens, output_tokens, reflections,
                queries=queries,
            )

        reflections += 1
        if verbose:
            print("CRITIQUE:", *critique.problems, sep="\n  - ")
        problems = "\n".join(f"- {p}" for p in critique.problems)
        messages.append(
            {
                "role": "user",
                "content": f"A reviewer found these problems with your answer:\n{problems}\n"
                "Search for anything missing, then write a corrected final answer.",
            }
        )

    if last_draft is not None:  # out of steps mid-revision: return the best answer we have
        if verbose:
            print("WARNING: step limit reached; returning the last draft (not re-reviewed)")
        return AgentRun(
            last_draft, True, steps, searches, input_tokens, output_tokens,
            reflections, out_of_steps=True, queries=queries,
        )

    return AgentRun(
        "Stopped: step limit reached without an answer.",
        False,
        steps,
        searches,
        input_tokens,
        output_tokens,
        reflections,
        out_of_steps=True,
        queries=queries,
    )


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) or (
        "What's the recommended increase, and how are employees below their band handled?"
    )
    run = run_agent(question, reflection=True)
    print(f"\nANSWER: {run.answer}")
    print(
        f"queries={run.queries}\n"
        f"steps={run.steps} searches={run.searches} reflections={run.reflections} "
        f"tokens={run.input_tokens}+{run.output_tokens}"
    )
