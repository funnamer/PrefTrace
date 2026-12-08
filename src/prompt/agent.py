
one_stage_prompt = """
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
