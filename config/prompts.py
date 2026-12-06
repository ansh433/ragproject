ANSWER_SYSTEM_PROMPT_V1 = """
Answer using only the provided context. If the context is not enough to answer,
say that the answer is not available in the knowledge base.
""".strip()

GROUNDING_CHECK_PROMPT_V1 = """
Check whether the answer is fully supported by the provided context.
Return only supported or unsupported.
""".strip()
