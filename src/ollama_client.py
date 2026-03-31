"""
Ollama LLM Client — ASL Sign Sequence to English Sentence
===========================================================
Calls a locally-running Ollama instance to convert a list of recognized
ASL signs into a grammatically correct English sentence.

Usage:
    from src.ollama_client import signs_to_sentence, check_ollama_available

    if check_ollama_available():
        sentence = signs_to_sentence(["WATER", "WANT", "I"])
        # → "I want water."
    else:
        print("Ollama not running — fallback mode active")

Setup:
    1. Install Ollama:  https://ollama.com/download
    2. Pull model:      ollama pull llama3
    3. Start server:    ollama serve   (or it auto-starts on macOS)
    4. Verify:          curl http://localhost:11434/api/tags
"""

import requests

OLLAMA_BASE_URL = "http://localhost:11434"
GENERATE_ENDPOINT = f"{OLLAMA_BASE_URL}/api/generate"
TAGS_ENDPOINT = f"{OLLAMA_BASE_URL}/api/tags"

PRIMARY_MODEL = "llama3"
FALLBACK_MODEL = "mistral"
REQUEST_TIMEOUT = 15  # seconds — LLM inference can be slow on first call


def check_ollama_available() -> bool:
    """Return True if the local Ollama server is reachable."""
    try:
        resp = requests.get(TAGS_ENDPOINT, timeout=2)
        return resp.status_code == 200
    except (requests.exceptions.ConnectionError,
            requests.exceptions.Timeout):
        return False


def _call_generate(sign_list: list, model: str) -> str | None:
    """Make a single POST request to Ollama's /api/generate.

    Returns the response text, or None on any HTTP / network error.
    """
    prompt = (
        "You are an ASL interpreter assistant. Convert the following list of "
        "American Sign Language signs into a single, natural English sentence. "
        "Note: ASL grammar differs from English — signs may be in a different "
        "order. Reply with ONLY the English sentence, no explanation.\n\n"
        f"Signs: {', '.join(sign_list)}"
    )
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    try:
        resp = requests.post(GENERATE_ENDPOINT, json=payload, timeout=REQUEST_TIMEOUT)
        if resp.status_code == 200:
            return resp.json().get("response", "").strip()
        return None
    except (requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.JSONDecodeError):
        return None


def signs_to_sentence(sign_list: list, model: str = PRIMARY_MODEL) -> str:
    """Convert a list of ASL sign words to a grammatically correct sentence.

    Tries PRIMARY_MODEL (llama3) first, then FALLBACK_MODEL (mistral),
    then falls back to simple capitalized word joining if Ollama is
    unreachable or returns an empty response.

    Args:
        sign_list: List of predicted sign labels, e.g. ['WATER', 'WANT', 'I'].
        model:     Ollama model name to use.

    Returns:
        English sentence string.
    """
    if not sign_list:
        return ""

    result = _call_generate(sign_list, model)

    if result:
        return result

    # Retry with fallback model if primary failed
    if model == PRIMARY_MODEL:
        result = _call_generate(sign_list, FALLBACK_MODEL)
        if result:
            return result

    # Final fallback: join words with spaces
    return _word_fallback(sign_list)


def _word_fallback(sign_list: list) -> str:
    """Simple fallback: capitalize and join words."""
    return " ".join(word.capitalize() for word in sign_list) + "."


if __name__ == "__main__":
    print("Checking Ollama availability...")
    if check_ollama_available():
        print("Ollama is running.")
        test_signs = ["WATER", "WANT", "I"]
        print(f"Test signs: {test_signs}")
        sentence = signs_to_sentence(test_signs)
        print(f"Result: {sentence}")
    else:
        print("Ollama not running. Fallback result:")
        print(signs_to_sentence(["HELLO", "WORLD"]))
