import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_BASE_PATH = PROJECT_ROOT / "knowledge_base" / "isl_alphabet.json"

_KB_CACHE = None


def load_knowledge_base(force_reload=False):
    """Load and cache the ISL alphabet information from JSON."""
    global _KB_CACHE

    if _KB_CACHE is not None and not force_reload:
        return _KB_CACHE

    if not KNOWLEDGE_BASE_PATH.exists():
        raise FileNotFoundError(
            f"Knowledge base not found: {KNOWLEDGE_BASE_PATH}"
        )

    with open(KNOWLEDGE_BASE_PATH, "r", encoding="utf-8") as file:
        _KB_CACHE = json.load(file)

    return _KB_CACHE


def retrieve_sign_information(letter):
    """
    Retrieve information about a requested ISL alphabet letter.
    Only returns information that has been verified and documented.
    """
    letter = letter.upper().strip()
    knowledge_base = load_knowledge_base()
    sign_info = knowledge_base.get(letter)

    if sign_info is None:
        return None

    if sign_info.get("status") != "verified":
        return {
            "letter": letter,
            "status": "needs_verification",
            "message": (
                "Verified information for this sign "
                "is not available yet."
            )
        }

    return sign_info


if __name__ == "__main__":
    print("Testing SignBridge ISL Retriever...\n")
    for letter in ["A", "B", "C", "D"]:
        result = retrieve_sign_information(letter)
        print(f"Letter: {letter}")
        print(result)
        print("-" * 40)