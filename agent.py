"""
Thoughtful AI Conversational Agent
-----------------------------------
Answers questions about Thoughtful AI's agents using a predefined dataset.
Falls back to Claude (claude-sonnet-4-20250514) for all other questions.

Usage:
    pip install anthropic
    export ANTHROPIC_API_KEY=your_key_here
    python agent.py
"""

import os
import anthropic

# ---------------------------------------------------------------------------
# Predefined dataset
# ---------------------------------------------------------------------------

DATASET = [
    {
        "question": "What does the eligibility verification agent (EVA) do?",
        "answer": (
            "EVA automates the process of verifying a patient's eligibility and benefits "
            "information in real-time, eliminating manual data entry errors and reducing "
            "claim rejections."
        ),
    },
    {
        "question": "What does the claims processing agent (CAM) do?",
        "answer": (
            "CAM streamlines the submission and management of claims, improving accuracy, "
            "reducing manual intervention, and accelerating reimbursements."
        ),
    },
    {
        "question": "How does the payment posting agent (PHIL) work?",
        "answer": (
            "PHIL automates the posting of payments to patient accounts, reducing "
            "manual effort and ensuring accurate, timely reconciliation of payments."
        ),
    },
    {
        "question": "Tell me about Thoughtful AI's agents.",
        "answer": (
            "Thoughtful AI provides a suite of AI-powered automation agents designed to "
            "streamline healthcare processes. These include Eligibility Verification (EVA), "
            "Claims Processing (CAM), and Payment Posting (PHIL), among others."
        ),
    },
    {
        "question": "What are the benefits of using Thoughtful AI's agents?",
        "answer": (
            "Using Thoughtful AI's Agents can significantly reduce administrative costs, "
            "improve operational efficiency, and reduce errors in critical processes like "
            "claims management and payment posting."
        ),
    },
]

# ---------------------------------------------------------------------------
# Retrieval: find the best matching predefined answer (keyword overlap)
# ---------------------------------------------------------------------------

def find_predefined_answer(user_input: str) -> str | None:
    """Return the best-matching predefined answer, or None if no good match."""
    tokens = set(user_input.lower().split())
    best_score, best_answer = 0, None

    for item in DATASET:
        question_tokens = set(item["question"].lower().split())
        score = len(tokens & question_tokens)
        if score > best_score:
            best_score, best_answer = score, item["answer"]

    # Require at least 2 overlapping tokens to count as a match
    return best_answer if best_score >= 2 else None


# ---------------------------------------------------------------------------
# LLM fallback via Anthropic API
# ---------------------------------------------------------------------------

def llm_fallback(conversation_history: list[dict], client: anthropic.Anthropic) -> str:
    """Send conversation history to Claude and return its response."""
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        system=(
            "You are a helpful conversational AI assistant. "
            "Answer the user's question clearly and concisely."
        ),
        messages=conversation_history,
    )
    return response.content[0].text


# ---------------------------------------------------------------------------
# Main chat loop
# ---------------------------------------------------------------------------

def chat():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY environment variable not set.")
        return

    client = anthropic.Anthropic(api_key=api_key)
    conversation_history: list[dict] = []

    print("\n┌─────────────────────────────────────────┐")
    print("│      Thoughtful AI Assistant            │")
    print("│  Ask me about EVA, CAM, PHIL, or more.  │")
    print("│  Type 'quit' or 'exit' to leave.        │")
    print("└─────────────────────────────────────────┘\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in {"quit", "exit"}:
            print("Agent: Goodbye! Have a great day.")
            break

        # Add user message to history
        conversation_history.append({"role": "user", "content": user_input})

        # Try predefined dataset first
        answer = find_predefined_answer(user_input)
        source = "dataset"

        if answer is None:
            # Fall back to LLM
            try:
                answer = llm_fallback(conversation_history, client)
                source = "llm"
            except anthropic.APIError as e:
                answer = f"Sorry, I ran into an error reaching the AI service: {e}"
                source = "error"

        # Add assistant response to history (for multi-turn context)
        conversation_history.append({"role": "assistant", "content": answer})

        tag = "[dataset]" if source == "dataset" else "[AI]" if source == "llm" else "[error]"
        print(f"\nAgent {tag}: {answer}\n")


if __name__ == "__main__":
    chat()
