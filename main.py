# from evaluate import recall_at, run_eval
from hybrid import rrf


def main():
    # results = run_eval()
    # single = [r for r in results if len(r.expected) == 1]
    # print(f"recall@1 (single answers): {recall_at(single, 1):.2f}")

    # for k in (1, 3, 5):
    #     print(f"recall@{k}: {recall_at(results, k):.2f}")

    # for r in results:
    #     if not any(x in r.received[:1] for x in r.expected):
    #         print(f"MISS @1  {r.question}")
    #         print(f"         expected: {r.expected}")
    #         print(f"         got:      {r.received[0]}")

    # chunks = load_chunks()
    # chunk_texts = [chunk.text for chunk in chunks]
    # bm25_results = bm25_search("What's the minimum salary for L4?", chunk_texts, 2)
    # for r in bm25_results:
    #     print(f"chunk index: {chunks[r[0]].id}, score: {r[1]}")

    for x in rrf([[0, 1, 2], [2, 0, 3]]):
        print(x)


if __name__ == "__main__":
    main()
