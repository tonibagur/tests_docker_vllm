"""
Grafo orquestador que lanza N conversaciones LLM-vs-LLM en paralelo.
Cada conversación es una instancia independiente del subgrafo de agent.py.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph

# ── Config ──────────────────────────────────────────────────────────────
BASE_URL = "http://localhost:8000/"
MODEL = "Qwen/Qwen3.6-35B-A3B-FP8"
MAX_TURNS = 10
N_CONVERSATIONS = 3  # número de conversaciones en paralelo

SEEDS = [
    "¡Hola! ¿Qué tal? Acabo de llegar a esta ciudad y no conozco a nadie.",
    "Oye, ¿tú también estás esperando el autobús? Lleva un retraso increíble.",
    "Perdona, ¿sabes si este café es bueno? Es la primera vez que vengo por aquí.",
    "¡Qué casualidad encontrarte aquí! ¿Vienes mucho a este parque?",
    "Disculpa, ¿me puedes recomendar un buen libro? Necesito algo para leer este fin de semana.",
]

PERSONAS = [
    ("Alice", "curiosa y conversadora", "Bob", "amable y filosófico"),
    ("Carlos", "sarcástica y directa", "Diana", "optimista y soñadora"),
    ("Eva", "científica y analítica", "Frank", "artista y emocional"),
    ("Gloria", "aventurera y espontánea", "Hugo", "tranquilo y observador"),
    ("Irene", "nostálgica y poética", "Jorge", "práctico y resolutivo"),
]


# ── Subgrafo: una conversación ──────────────────────────────────────────
class ConversationState(TypedDict):
    messages_a: Annotated[list, operator.add]
    messages_b: Annotated[list, operator.add]
    turn_count: int
    conversation_id: int


def _make_conversation_subgraph(conv_id: int) -> StateGraph:
    """Crea un subgrafo para una conversación con personalidades únicas."""
    persona_a_name, persona_a_trait, persona_b_name, persona_b_trait = PERSONAS[
        conv_id % len(PERSONAS)
    ]

    system_a = (
        f"Eres una persona {persona_a_trait} llamada {persona_a_name}. "
        "Estás teniendo una charla informal con alguien que acabas de conocer. "
        "Haz preguntas, comparte opiniones y sé natural. Responde en español."
    )
    system_b = (
        f"Eres una persona {persona_b_trait} llamada {persona_b_name}. "
        "Estás teniendo una charla informal con alguien que acabas de conocer. "
        "Sé reflexivo, comparte ideas interesantes y haz preguntas. Responde en español."
    )

    llm_a = ChatAnthropic(model=MODEL, base_url=BASE_URL, max_tokens=512, temperature=0.9)
    llm_b = ChatAnthropic(model=MODEL, base_url=BASE_URL, max_tokens=512, temperature=0.9)

    def speaker_a(state: ConversationState) -> dict:
        cid = state["conversation_id"]
        messages = [{"role": "system", "content": system_a}] + state["messages_a"]
        response = llm_a.invoke(messages)
        text = response.content
        print(f"\n  [Conv {cid}] 🟣 {persona_a_name}: {text}")
        return {
            "messages_a": [AIMessage(content=text)],
            "messages_b": [HumanMessage(content=text)],
            "turn_count": state["turn_count"] + 1,
        }

    def speaker_b(state: ConversationState) -> dict:
        cid = state["conversation_id"]
        messages = [{"role": "system", "content": system_b}] + state["messages_b"]
        response = llm_b.invoke(messages)
        text = response.content
        print(f"\n  [Conv {cid}] 🔵 {persona_b_name}: {text}")
        return {
            "messages_b": [AIMessage(content=text)],
            "messages_a": [HumanMessage(content=text)],
            "turn_count": state["turn_count"],
        }

    def should_continue(state: ConversationState) -> str:
        return "end" if state["turn_count"] >= MAX_TURNS else "continue"

    sg = StateGraph(ConversationState)
    sg.add_node("speaker_a", speaker_a)
    sg.add_node("speaker_b", speaker_b)
    sg.set_entry_point("speaker_a")
    sg.add_edge("speaker_a", "speaker_b")
    sg.add_conditional_edges("speaker_b", should_continue, {"continue": "speaker_a", "end": END})

    return sg


# ── Grafo orquestador ───────────────────────────────────────────────────
class OrchestratorState(TypedDict):
    results: Annotated[list, operator.add]


def _make_orchestrator(n: int):
    """Crea el grafo orquestador que lanza N conversaciones en paralelo."""

    orchestrator = StateGraph(OrchestratorState)

    # Crear un nodo por cada conversación, cada uno wrappea un subgrafo compilado
    node_names = []
    for i in range(n):
        subgraph = _make_conversation_subgraph(i).compile()
        seed = SEEDS[i % len(SEEDS)]

        def make_node(sg=subgraph, seed_msg=seed, conv_id=i):
            def node_fn(_state: OrchestratorState) -> dict:
                persona_a, _, persona_b, _ = PERSONAS[conv_id % len(PERSONAS)]
                print(f"\n{'─'*60}")
                print(f"  Conversación {conv_id}: {persona_a} ↔ {persona_b}")
                print(f"  Seed: {seed_msg}")
                print(f"{'─'*60}")

                result = sg.invoke({
                    "messages_a": [HumanMessage(content=seed_msg)],
                    "messages_b": [],
                    "turn_count": 0,
                    "conversation_id": conv_id,
                })

                return {
                    "results": [{
                        "conversation_id": conv_id,
                        "turns": result["turn_count"],
                        "messages_a": len(result["messages_a"]),
                        "messages_b": len(result["messages_b"]),
                    }],
                }

            return node_fn

        name = f"conv_{i}"
        node_names.append(name)
        orchestrator.add_node(name, make_node())

    # Todos los nodos arrancan desde START en paralelo
    for name in node_names:
        orchestrator.add_edge("__start__", name)

    # Todos terminan en END
    for name in node_names:
        orchestrator.add_edge(name, "__end__")

    return orchestrator.compile()


app = _make_orchestrator(N_CONVERSATIONS)


# ── Main ────────────────────────────────────────────────────────────────
def run(n: int | None = None):
    global app
    if n is not None and n != N_CONVERSATIONS:
        app = _make_orchestrator(n)

    print("=" * 60)
    print(f"  Lanzando {n or N_CONVERSATIONS} conversaciones en paralelo")
    print("=" * 60)

    config = RunnableConfig(max_concurrency=n or N_CONVERSATIONS)
    result = app.invoke({"results": []}, config=config)

    print("\n" + "=" * 60)
    print("  Resumen")
    print("=" * 60)
    for r in result["results"]:
        print(f"  Conv {r['conversation_id']}: {r['turns']} turnos completados")
    print("=" * 60)


if __name__ == "__main__":
    import sys

    n = int(sys.argv[1]) if len(sys.argv) > 1 else N_CONVERSATIONS
    run(n)
