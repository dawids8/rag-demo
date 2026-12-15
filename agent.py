"""A ReAct agent over the handbook: the model decides when and what to search."""

from dataclasses import dataclass

from anthropic.types import MessageParam, ToolParam, ToolResultBlockParam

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

MAX_STEPS = 5


@dataclass
class AgentRun:
    answer: str
    finished: bool  # False when MAX_STEPS ran out
    steps: int  # LLM calls
    searches: int  # search_docs calls
    input_tokens: int
    output_tokens: int


def search_docs(query: str) -> str:
    return "\n\n".join(f"[{c.id}]\n{c.text}" for c in retrieve(query))


def run_tool(block) -> ToolResultBlockParam:
    args = block.input
    query = args.get("query") if isinstance(args, dict) else None

    if not isinstance(query, str):
        return {
            "type": "tool_result",
            "tool_use_id": block.id,
            "is_error": True,
            "content": 'search_docs needs {"query": "<text>"}',
        }

    return {"type": "tool_result", "tool_use_id": block.id, "content": search_docs(query)}


def run_agent(question: str, verbose: bool = True) -> AgentRun:
    messages: list[MessageParam] = [{"role": "user", "content": question}]
    steps = searches = input_tokens = output_tokens = 0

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

        if response.stop_reason != "tool_use":  # no tool requested -> final answer
            answer = "".join(b.text for b in response.content if b.type == "text")
            return AgentRun(answer, True, steps, searches, input_tokens, output_tokens)

        tool_results = [run_tool(b) for b in response.content if b.type == "tool_use"]
        searches += len(tool_results)

        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": tool_results})

    return AgentRun(
        "Stopped: step limit reached without an answer.",
        False, steps, searches, input_tokens, output_tokens,
    )


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) or (
        "What's the recommended increase, and how are employees below their band handled?"
    )
    run = run_agent(question)
    print(f"\nANSWER: {run.answer}")
    print(f"steps={run.steps} searches={run.searches} "
          f"tokens={run.input_tokens}+{run.output_tokens}")
