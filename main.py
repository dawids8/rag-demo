from evaluate import recall_at, run_eval


def main():
    results = run_eval()
    for k in (1, 3, 5):
        print(f"recall@{k}: {recall_at(results, k):.2f}")


if __name__ == "__main__":
    main()
