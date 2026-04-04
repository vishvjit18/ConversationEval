"""Centralised ChatPromptTemplates for the 3-step evaluation chain."""
from langchain_core.prompts import ChatPromptTemplate

_SYSTEM = (
    "You are an expert conversation analyst trained to evaluate "
    "human communication patterns across psychological, linguistic, and behavioral "
    "dimensions. You are precise, evidence-based, and consistent."
)

step1_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _SYSTEM),
        (
            "human",
            "Here is a conversation:\n\n{conversation}\n\n"
            "Summarize the key observable traits of each speaker in 3–5 sentences. "
            "Be specific: note tone, word choice, emotional cues, response patterns, "
            "and any notable behavioral signals.",
        ),
    ]
)

step2_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _SYSTEM),
        (
            "human",
            "Here is a conversation:\n\n{conversation}\n\n"
            "Summarize the key observable traits of each speaker in 3–5 sentences.",
        ),
        ("ai", "{trait_summary}"),
        (
            "human",
            "For each of the following facets, quote 1–2 specific lines from the "
            "conversation as evidence, or write 'insufficient evidence' if the "
            "conversation does not contain a clear signal.\n\n"
            "Facets:\n{facet_list}\n\n"
            "Rules:\n"
            "- Output ONE line per facet, in the same order as the list above.\n"
            "- Do NOT group by speaker. Each line must start with the facet name.\n"
            "- Format: FACET_NAME: <direct quote or 'insufficient evidence'>\n\n",
        ),
    ]
)

step3_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _SYSTEM),
        (
            "human",
            "Here is a conversation:\n\n{conversation}\n\n"
            "Summarize the key observable traits of each speaker in 3–5 sentences.",
        ),
        ("ai", "{trait_summary}"),
        (
            "human",
            "For each of the following facets, quote 1–2 specific lines from the "
            "conversation as evidence.\n\nFacets:\n{facet_list}",
        ),
        ("ai", "{evidence_text}"),
        (
            "human",
            "Based on your trait summary and the evidence you identified, assign "
            "a score and confidence for each of these facets:\n{facet_list}\n\n"
            "SCORING RULES — read carefully before assigning any score:\n\n"
            "Score scale:\n"
            "  1 = absent or not observable — USE THIS when you wrote 'insufficient\n"
            "      evidence' above, or when the conversation gives no signal at all.\n"
            "      This is the CORRECT default for facets with no direct evidence.\n"
            "  2 = a weak or ambiguous hint exists (indirect implication only)\n"
            "  3 = one clear, direct quote supports this facet\n"
            "  4 = multiple quotes or one very explicit demonstration\n"
            "  5 = the trait is repeatedly and unambiguously dominant throughout\n\n"
            "Confidence (0.0–1.0):\n"
            "  0.0–0.2 — facet cannot be inferred from this conversation at all\n"
            "  0.1–0.3 — you wrote 'insufficient evidence'; score must be 1\n"
            "  0.4–0.6 — weak or indirect evidence; score should be 1 or 2\n"
            "  0.7–0.9 — one direct supporting quote; score 3 or 4\n"
            "  1.0     — multiple explicit quotes; score 4 or 5 only\n\n"
            "You MUST return exactly one JSON object per facet. "
            "Respond with ONLY a valid JSON array. No explanation, no markdown fences:\n"
            '[{{"facet": "...", "score": 1, "confidence": 0.2, '
            '"evidence_summary": "No signal in the conversation."}}]',
        ),
    ]
)
