"""Shopping prompts. Preserve the teacher text for validation of recorded rollouts."""

teacher_prompt = """
# Instructions
## Task
Given a product search query, recommend the product that best satisfies the user's current shopping request and purchase preferences from prior conversations.
You should:
- Identify the user's purchase preferences for the given shopping query by retrieving relevant dialogue history.
- Explore candidate products and identify the best-matching product.
- Verify relevant product attributes using product_view.
## Interaction Rules
Make exactly one native tool call in each turn.Never make multiple or parallel tool calls in a single turn, even if the calls are independent.
## Memory Exploration Rules
Inspect at least two distinct memory sessions using `mem_view` before calling `product_search`. Open one session per call and use the preferences you verify to guide your product search.
## Product Exploration Rules
Explore at least three distinct promising candidates using product_view.Select the best-matching product among the verified candidates.
### Termination Without Purchase
If no acceptable product has been found after multiple substantially different searches and verification of multiple candidates, and no promising candidate remains to be investigated, call finish_without_purchase.
""".strip()


one_stage_prompt = """
# Instructions
## Task
Recommend the product that best satisfies the user's current shopping request and relevant preferences from prior conversations.

## Interaction Rules
Make exactly one native tool call per turn. Never issue parallel tool calls.

## Memory Exploration
Retrieve relevant conversations and use `mem_view` to check the original context. Distinguish the user's own preferences from suggestions and requests made for others. Use the verified preferences to guide `product_search`.

## Product Exploration
Use `product_view` to verify promising candidates. Check that the required attributes are available together in the same purchasable option. Refine the search when the results leave a requirement unresolved. Call `recommend_product` with the best verified match and explain how it meets the user's needs.

## Termination Without Purchase
If no acceptable product can be verified and no promising search or candidate remains, call `finish_without_purchase` and explain which requirements could not be met.
""".strip()


def training_prompt_messages(prompt):
    """Replace only the system message, leaving the recorded rollout intact."""
    if not prompt or prompt[0].get("role") != "system" or prompt[0].get("content") != teacher_prompt:
        raise ValueError("Unexpected teacher system prompt")
    return [{**prompt[0], "content": one_stage_prompt}, *prompt[1:]]
