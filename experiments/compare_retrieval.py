"""
Part A: test questions, and whole files against headed sections.

    python experiments/compare_retrieval.py
"""

import chromadb

from server.config import CONFIG
from server.indexer import EMBEDDING_FUNCTION

# (question, file that should answer, words the retrieved text must contain)
TESTS = [
    ("What time do you close on Friday?", "hours_access.txt", "friday: 8:00 to 22:00"),
    ("Can I bring my dog?", "faq.txt", "dogs are welcome"),
    ("Do you have oat milk?", "allergens.txt", "oat milk"),
    ("How much is a ham sandwich?", "menu_food.txt", "$5.80"),
    ("Where can I park my car?", "hours_access.txt", "no car park"),
    ("I want something warm to drink, it is freezing outside", "menu_drinks.txt", "chocolate"),
]


def ask(collection, question, k):
    r = collection.query(query_texts=["query: " + question], n_results=k)
    return [
        (meta["source"], meta.get("section", "whole file"), dist, doc.removeprefix("passage: "))
        for meta, dist, doc in zip(r["metadatas"][0], r["distances"][0], r["documents"][0])
    ]


def main():
    client = chromadb.PersistentClient(path=str(CONFIG["chroma_path"]))
    for name, label in (("documents", "BEFORE: one entry per file"),
                        ("sections", "AFTER: one entry per heading, with metadata")):
        collection = client.get_collection(name, embedding_function=EMBEDDING_FUNCTION)
        print("\n" + "=" * 72 + f"\n{label} ({collection.count()} entries)\n" + "=" * 72)
        right_file = has_answer = chars = 0
        for question, source, words in TESTS:
            hits = ask(collection, question, 3)
            print(f"\nQ: {question}")
            for rank, (src, section, dist, text) in enumerate(hits, 1):
                print(f"   {rank}. {src} | {section} | distance {dist:.3f}")
            top = hits[0]
            ok_file = top[0] == source
            ok_text = words in top[3].lower()
            print(f"   top-1 text: {' '.join(top[3].split())[:150]}...")
            print(f"   right file first: {ok_file} | answer inside top-1: {ok_text}")
            right_file += ok_file
            has_answer += ok_text
            chars += len(top[3])
        n = len(TESTS)
        print(f"\nSUMMARY  right file first: {right_file}/{n}  "
              f"answer in top-1: {has_answer}/{n}  average top-1 length: {chars // n} characters")

    print("\n" + "=" * 72 + "\nEffect of top K (sections)\n" + "=" * 72)
    for k in (1, 3, 5):
        found = sum(any(w in h[3].lower() for h in ask(collection, q, k)) for q, _, w in TESTS)
        print(f"k={k}: answer found for {found}/{len(TESTS)} questions")


if __name__ == "__main__":
    main()
