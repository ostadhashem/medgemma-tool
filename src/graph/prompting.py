from typing import List

TEMPLATE = """You are a medical AI assistant. Use the provided image-derived descriptions to answer the question.
Be concise but specific, and state uncertainty if applicable.

Question:
{question}

Image-derived descriptions:
{captions}

Final answer:
"""

def build_prompt(question: str, captions: List[str]) -> str:
    joined = "\n- " + "\n- ".join(captions)
    return TEMPLATE.format(question=question.strip(), captions=joined)
