from anthropic.types import MessageParam, ToolParam, ToolResultBlockParam

from config import LLM_MODEL
from corpus import index_texts, load_chunks
from models import anthropic_client, embedding_model, reranker_model
from rerank import rerank_search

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
    "Answer questions about the Harborline handbook using only search_docs topults. "
    "Before each search, briefly state what you are looking for. "
    "Cite chunk ids in square brackets, e.g. [06-paid-time-off#carryover]. "
    "If the handbook doesn't cover it, say so."
)

MAX_STEPS = 5

model = embedding_model()
chunks = load_chunks()
texts = index_texts(chunks)
vectors = model.encode(texts).tolist()


def search_docs(query: str) -> list[tuple[str, str]]:
    query_vec = model.encode(query).tolist()

    top = rerank_search(
        query,
        query_vec,
        vectors,
        texts,
        reranker_model(),
        k=5,
        depth=20,
    )

    return [(chunks[i].id, chunks[i].text) for i, _ in top]


def format_results(results: list[tuple[str, str]]) -> str:
    return "\n\n".join(f"[{chunk_id}]\n{text}" for chunk_id, text in results)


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

    return {
        "type": "tool_result",
        "tool_use_id": block.id,
        "content": format_results(search_docs(query)),
    }


def run_agent(question: str) -> str:
    messages: list[MessageParam] = [{"role": "user", "content": question}]

    for _ in range(MAX_STEPS):
        response = anthropic_client().messages.create(
            model=LLM_MODEL,
            max_tokens=2048,
            system=SYSTEM,
            tools=TOOLS,
            messages=messages,
        )

        for block in response.content:
            if block.type == "text":
                print(f"THOUGHT: {block.text}")
            elif block.type == "tool_use":
                print(f"ACTION: {block.name}({block.input})")

        if response.stop_reason != "tool_use":
            return "Answer: ".join(b.text for b in response.content if b.type == "text")

        messages.append({"role": "assistant", "content": response.content})
        messages.append(
            {
                "role": "user",
                "content": [
                    run_tool(b) for b in response.content if b.type == "tool_use"
                ],
            }
        )

    return "Stopped: step limit reached without an answer."


if __name__ == "__main__":
    print(
        run_agent(
            "What's the recommended increase, and how are employees below their band handled?"
        )
    )
