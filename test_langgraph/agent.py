"""
Agente LangGraph: dos LLMs conversando entre sí.
Cada uno cree que habla con un humano.
Usa Anthropic API con base_url personalizada.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, StateGraph

# ── Config ──────────────────────────────────────────────────────────────
BASE_URL = "http://localhost:8000/"
MODEL = "Qwen/Qwen3.5-27B"
MAX_TURNS = 10  # máximo de intercambios antes de parar


# ── State ───────────────────────────────────────────────────────────────
class ConversationState(TypedDict):
    messages_a: Annotated[list, operator.add]  # historial desde la perspectiva de A
    messages_b: Annotated[list, operator.add]  # historial desde la perspectiva de B
    turn_count: int


# ── LLMs ────────────────────────────────────────────────────────────────
llm_a = ChatAnthropic(
    model=MODEL,
    base_url=BASE_URL,
    max_tokens=512,
    temperature=0.9,
)

llm_b = ChatAnthropic(
    model=MODEL,
    base_url=BASE_URL,
    max_tokens=512,
    temperature=0.9,
)

# System prompts: cada LLM cree que habla con un humano
SYSTEM_A = (
    "Eres una persona curiosa y conversadora llamada Alice. "
    "Estás teniendo una charla informal con alguien que acabas de conocer. "
    "Haz preguntas, comparte opiniones y sé natural. Responde en español."
)

SYSTEM_B = (
    "Eres una persona amable y filosófica llamada Bob. "
    "Estás teniendo una charla informal con alguien que acabas de conocer. "
    "Sé reflexivo, comparte ideas interesantes y haz preguntas. Responde en español."
)


# ── Nodos ───────────────────────────────────────────────────────────────
def alice_speaks(state: ConversationState) -> dict:
    """Alice genera su respuesta. Recibe el historial donde los mensajes
    de Bob aparecen como HumanMessage (para ella, Bob es "el humano")."""
    messages = [{"role": "system", "content": SYSTEM_A}] + state["messages_a"]
    response = llm_a.invoke(messages)
    alice_text = response.content

    print(f"\n🟣 Alice: {alice_text}")

    return {
        # Para Alice: su respuesta es un AIMessage
        "messages_a": [AIMessage(content=alice_text)],
        # Para Bob: lo que dice Alice es un HumanMessage (Bob cree que habla con un humano)
        "messages_b": [HumanMessage(content=alice_text)],
        "turn_count": state["turn_count"] + 1,
    }


def bob_speaks(state: ConversationState) -> dict:
    """Bob genera su respuesta. Recibe el historial donde los mensajes
    de Alice aparecen como HumanMessage (para él, Alice es "el humano")."""
    messages = [{"role": "system", "content": SYSTEM_B}] + state["messages_b"]
    response = llm_b.invoke(messages)
    bob_text = response.content

    print(f"\n🔵 Bob:   {bob_text}")

    return {
        # Para Bob: su respuesta es un AIMessage
        "messages_b": [AIMessage(content=bob_text)],
        # Para Alice: lo que dice Bob es un HumanMessage (Alice cree que habla con un humano)
        "messages_a": [HumanMessage(content=bob_text)],
        "turn_count": state["turn_count"],
    }


def should_continue(state: ConversationState) -> str:
    """Decide si la conversación continúa o termina."""
    if state["turn_count"] >= MAX_TURNS:
        return "end"
    return "continue"


# ── Grafo ───────────────────────────────────────────────────────────────
graph = StateGraph(ConversationState)

graph.add_node("alice", alice_speaks)
graph.add_node("bob", bob_speaks)

graph.set_entry_point("alice")

graph.add_edge("alice", "bob")

graph.add_conditional_edges(
    "bob",
    should_continue,
    {
        "continue": "alice",
        "end": END,
    },
)

app = graph.compile()


# ── Main ────────────────────────────────────────────────────────────────
def run():
    print("=" * 60)
    print("  Conversación LLM vs LLM (cada uno cree hablar con un humano)")
    print("=" * 60)

    # Mensaje inicial para arrancar la conversación
    seed = "¡Hola! ¿Qué tal? Acabo de llegar a esta ciudad y no conozco a nadie."

    initial_state: ConversationState = {
        # Alice arranca: el seed es como si "alguien" le hablara primero
        "messages_a": [HumanMessage(content=seed)],
        "messages_b": [],
        "turn_count": 0,
    }

    print(f"\n💬 Seed:  {seed}")

    app.invoke(initial_state)

    print("\n" + "=" * 60)
    print("  Conversación finalizada")
    print("=" * 60)


if __name__ == "__main__":
    run()
