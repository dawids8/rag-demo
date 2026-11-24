from sentence_transformers import SentenceTransformer

from similarity import cosine


def main():
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    texts = [
        "How do I restart a pod?",
        "Steps to reboot a Kubernetes pod",
        "Best pizza in New Jersey",
    ]

    vectors = model.encode(texts)
    print(len(vectors[0]))
    print("0–1", cosine(vectors[0], vectors[1]))  # restart pod  vs  reboot pod
    print("0–2", cosine(vectors[0], vectors[2]))  # restart pod  vs  pizza
    print("1–2", cosine(vectors[1], vectors[2]))  # reboot pod   vs  pizza


if __name__ == "__main__":
    main()
