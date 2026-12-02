"""
Agente ReAct con LangGraph: piensa -> actúa (herramienta) -> observa -> responde.

    START -> agent --(¿pidió herramienta?)--> tools -> agent -> ... -> END

El grafo decide solo cuándo usar una herramienta (tools_condition); no hay
if/else manuales. Con un checkpointer, cada thread_id conserva su conversación.
"""

import os

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    trim_messages,
)
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from tools import TOOLS

RECURSION_LIMIT = 10   # techo de pasos por pregunta: evita bucles y gastos inesperados
MAX_MESSAGES = 20      # cuántos mensajes recientes ve el modelo (el estado guarda todos)

DEFAULT_MODELS = {"anthropic": "claude-haiku-5-5", "openai": "gpt-4o-mini"}
API_KEY_VARS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}

SYSTEM_PROMPT = (
    "Sos un asistente que responde preguntas sobre pedidos de clientes. "
    "Para cualquier dato de un cliente o de un pedido usá las herramientas: "
    "nunca inventes números, fechas ni productos. "
    "Si para responder necesitás más de un dato, llamá a las herramientas las "
    "veces que haga falta, una tras otra. "
    "Si una herramienta devuelve un error, no lo ignores: reintentá con "
    "otros datos si tiene sentido, o pedile al usuario la aclaración que falta. "
    "Si el usuario hace una pregunta de seguimiento ('¿y el último?'), "
    "usá el contexto de la conversación. "
    "Respondé en castellano, breve y con los montos en pesos."
)


class AgentState(MessagesState):
    """
    Estado del grafo. Hereda `messages` de MessagesState, que ya trae la regla
    add_messages: los mensajes nuevos se AGREGAN al historial, no lo reemplazan.
    """


def build_model(provider: str | None = None) -> BaseChatModel:
    """Crea el modelo de chat según LLM_PROVIDER (anthropic u openai)."""
    provider = (provider or os.getenv("LLM_PROVIDER") or "anthropic").strip().lower()

    if provider not in API_KEY_VARS:
        raise ValueError(
            f"Proveedor no soportado: {provider}. Usá 'anthropic' u 'openai'."
        )
    if not os.getenv(API_KEY_VARS[provider]):
        raise ValueError(
            f"No se encontró {API_KEY_VARS[provider]}: completala en el archivo .env."
        )

    model_name = os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider]
    if provider == "openai":
        return ChatOpenAI(model=model_name, temperature=0, timeout=60)
    return ChatAnthropic(model=model_name, temperature=0, timeout=60)


def recent_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    """
    Lo que ve el modelo: el turno actual completo (desde la última pregunta del
    usuario) más la parte más reciente del historial anterior, hasta MAX_MESSAGES.

    El turno actual nunca se recorta: si se cortara un pedido de herramienta de
    su resultado, el modelo se quedaría sin contexto. El historial viejo se
    recorta siempre empezando en una pregunta del usuario.
    """
    start = max(
        (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0
    )
    history, current = messages[:start], messages[start:]
    budget = MAX_MESSAGES - len(current)
    if budget > 0 and history:
        history = trim_messages(
            history,
            max_tokens=budget,
            token_counter=len,          # cuenta mensajes, no tokens
            strategy="last",
            start_on="human",
        )
    else:
        history = []
    return [*history, *current]


def build_graph(
    model: BaseChatModel, checkpointer: BaseCheckpointSaver
) -> CompiledStateGraph:
    """
    Arma y compila el grafo del agente con las herramientas de tools.py.

    El checkpointer es obligatorio: `ask` lo usa para separar los mensajes de
    cada turno y para recordar la conversación de cada thread_id.
    """
    # bind_tools le "presenta" las herramientas al modelo: en cada turno puede
    # responder con texto (respuesta final) o con un pedido de herramienta.
    llm = model.bind_tools(TOOLS)

    async def call_model(state: AgentState) -> dict[str, list[BaseMessage]]:
        response = await llm.ainvoke(
            [SystemMessage(content=SYSTEM_PROMPT), *recent_messages(state["messages"])]
        )
        return {"messages": [response]}

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", ToolNode(TOOLS))

    workflow.add_edge(START, "agent")
    # tools_condition: si el último mensaje pide una herramienta va a "tools";
    # si no, termina. Después de ejecutar la herramienta siempre se vuelve al
    # agente para que lea el resultado: esa flecha cierra el ciclo.
    workflow.add_conditional_edges("agent", tools_condition)
    workflow.add_edge("tools", "agent")

    return workflow.compile(checkpointer=checkpointer)


async def ask(
    app: CompiledStateGraph, question: str, thread_id: str
) -> list[BaseMessage]:
    """
    Hace una pregunta dentro de una conversación (thread_id).

    Returns:
        Solo los mensajes de este turno: la pregunta, los pedidos de herramienta,
        sus resultados y la respuesta final.

    Raises:
        GraphRecursionError: Si el agente supera RECURSION_LIMIT pasos.
    """
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
    }
    before = (await app.aget_state(config)).values.get("messages", [])
    result = await app.ainvoke({"messages": [HumanMessage(content=question)]}, config)
    return result["messages"][len(before):]


def final_text(turn: list[BaseMessage]) -> str:
    """Texto de la respuesta final del agente."""
    return turn[-1].text
