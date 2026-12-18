"""Inspect the knowledge retrieval step without calling an LLM."""
from retrieve_knowledge import KNOWLEDGE_FILE, load_sections, best_section


def main():
    sections = load_sections(KNOWLEDGE_FILE)
    print("Local search   |  ", len(sections), "knowledge sections")
    for query in ("model evaluation", "retrieval augmented generation", "zyxwvu"):
        print()
        print("Query:", query)
        match = best_section(query, sections)
        if match is None:
            print("No matching section")
        else:
            title, text, score = match
            print(f"{title}   |   lexical score {score}")
            print(text.split(". ")[0].rstrip(".") + ".")


if __name__ == "__main__":
    main()
