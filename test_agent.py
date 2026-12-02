"""
Tests del agente. No necesitan clave ni internet: el modelo de lenguaje se
reemplaza por uno "guionado" que responde, en orden, lo que le indiquemos.
"""

import json
from typing import Any, get_type_hints

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import MessagesState
from pydantic import Field

from agent import (
    MAX_MESSAGES,
    RECURSION_LIMIT,
    AgentState,
    ask,
    build_graph,
    build_model,
    final_text,
)
from main import DEMO_QUESTIONS, main, run_demo
from traza import format_trace, messages_to_trace


class ScriptedModel(BaseChatModel):
    """Modelo falso: devuelve las respuestas del guion y anota qué recibió."""

    replies: list[AIMessage]
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    position: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":
        return self  # el guion ya decide cuándo pedir herramientas

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        reply = self.replies[min(self.position, len(self.replies) - 1)]
        self.position += 1
        # Copia sin id: si se repite el mismo mensaje, add_messages lo
        # confundiría con el anterior (mismo id) y lo reemplazaría.
        fresh = reply.model_copy(deep=True, update={"id": None})
        return ChatResult(generations=[ChatGeneration(message=fresh)])


def tool_call(name: str, call_id: str, **args: Any) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


def tool_messages(messages: list[BaseMessage]) -> list[ToolMessage]:
    return [m for m in messages if isinstance(m, ToolMessage)]


def text_of(messages: list[BaseMessage]) -> str:
    return " ".join(str(m.content) for m in messages)


# --- Estructura del grafo ---

def test_el_estado_hereda_de_messages_state():
    assert MessagesState in AgentState.__orig_bases__
    assert "messages" in get_type_hints(AgentState, include_extras=True)


def test_el_grafo_tiene_nodo_de_modelo_y_nodo_de_herramientas():
    app = build_graph(ScriptedModel(replies=[AIMessage(content="hola")]), MemorySaver())

    assert {"agent", "tools"} <= set(app.get_graph().nodes)


def test_el_grafo_exige_checkpointer_porque_ask_lo_necesita():
    with pytest.raises(TypeError):
        build_graph(ScriptedModel(replies=[AIMessage(content="hola")]))


# --- Autonomía y ciclo ReAct ---

async def test_si_no_hace_falta_herramienta_responde_directo():
    app = build_graph(ScriptedModel(replies=[AIMessage(content="Hola, ¿en qué te ayudo?")]), MemorySaver())

    turn = await ask(app, "Hola", "t1")

    assert tool_messages(turn) == []
    assert final_text(turn) == "Hola, ¿en qué te ayudo?"


async def test_el_agente_pide_la_herramienta_observa_y_responde():
    model = ScriptedModel(replies=[
        tool_call("buscar_pedidos", "c1", cliente_id=102),
        AIMessage(content="El cliente 102 tuvo 3 pedidos por $14.500."),
    ])
    app = build_graph(model, MemorySaver())

    turn = await ask(app, "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?", "t1")

    [observation] = tool_messages(turn)
    assert json.loads(observation.content)["total"] == 14500
    assert final_text(turn) == "El cliente 102 tuvo 3 pedidos por $14.500."
    # El modelo vio el resultado de la herramienta antes de responder.
    assert any(isinstance(m, ToolMessage) for m in model.calls[1])


async def test_razonamiento_multi_paso_usa_la_herramienta_dos_veces():
    model = ScriptedModel(replies=[
        tool_call("buscar_pedidos", "c1", cliente_id=205),
        tool_call("obtener_detalle_pedido", "c2", pedido_id=2004),
        AIMessage(content="Su último pedido incluyó una webcam y un soporte."),
    ])
    app = build_graph(model, MemorySaver())

    turn = await ask(app, "¿Qué incluía el último pedido del cliente 205?", "t1")

    assert len(tool_messages(turn)) == 2
    assert "Webcam HD" in tool_messages(turn)[1].content


async def test_un_error_de_la_herramienta_vuelve_al_modelo_para_otro_intento():
    model = ScriptedModel(replies=[
        tool_call("buscar_pedidos", "c1", cliente_id=999),
        AIMessage(content="No encuentro al cliente 999, ¿podés verificar el número?"),
    ])
    app = build_graph(model, MemorySaver())

    turn = await ask(app, "¿Y el cliente 999?", "t1")

    assert "no encontrado" in tool_messages(turn)[0].content.lower()
    assert "no encontrado" in text_of(model.calls[1]).lower()
    assert "verificar" in final_text(turn)


async def test_argumentos_invalidos_no_tumban_al_agente():
    model = ScriptedModel(replies=[
        tool_call("buscar_pedidos", "c1", cliente_id="abc"),
        tool_call("buscar_pedidos", "c2", cliente_id=102),
        AIMessage(content="Listo."),
    ])
    app = build_graph(model, MemorySaver())

    turn = await ask(app, "pedidos del cliente 102", "t1")

    first, second = tool_messages(turn)
    assert first.status == "error"                      # el error vuelve como texto
    assert json.loads(second.content)["pedidos"] == 3   # y el segundo intento funciona


# --- Límite de pasos ---

async def test_el_limite_de_recursion_corta_un_bucle_infinito():
    model = ScriptedModel(replies=[tool_call("buscar_pedidos", "c", cliente_id=102)])
    app = build_graph(model, MemorySaver())

    with pytest.raises(GraphRecursionError):
        await ask(app, "pedidos del cliente 102", "t1")

    assert len(model.calls) <= RECURSION_LIMIT


# --- Memoria ---

async def test_el_historial_se_recuerda_dentro_del_mismo_thread_id():
    model = ScriptedModel(replies=[AIMessage(content="ok")])
    app = build_graph(model, MemorySaver())

    await ask(app, "Mi cliente es el 102", "sesion-1")
    await ask(app, "¿Y el último pedido?", "sesion-1")
    await ask(app, "¿Y el último pedido?", "sesion-2")

    assert "Mi cliente es el 102" in text_of(model.calls[1])    # misma sesión: recuerda
    assert "Mi cliente es el 102" not in text_of(model.calls[2])  # otra sesión: no


async def test_la_memoria_sobrevive_a_reiniciar_el_programa(tmp_path):
    db = str(tmp_path / "checkpoints.db")
    first = ScriptedModel(replies=[AIMessage(content="ok")])
    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        await ask(build_graph(first, saver), "Mi cliente es el 102", "sesion-1")

    second = ScriptedModel(replies=[AIMessage(content="ok")])
    async with AsyncSqliteSaver.from_conn_string(db) as saver:   # "programa nuevo"
        await ask(build_graph(second, saver), "¿Y el último pedido?", "sesion-1")

    assert "Mi cliente es el 102" in text_of(second.calls[0])


async def test_ask_devuelve_solo_los_mensajes_del_turno():
    app = build_graph(ScriptedModel(replies=[AIMessage(content="ok")]), MemorySaver())

    await ask(app, "primera", "t1")
    turn = await ask(app, "segunda", "t1")

    assert [m.content for m in turn] == ["segunda", "ok"]


# --- Estado que crece ---

async def test_el_modelo_solo_ve_los_ultimos_mensajes():
    model = ScriptedModel(replies=[AIMessage(content="ok")])
    app = build_graph(model, MemorySaver())

    for i in range(MAX_MESSAGES):               # cada turno suma 2 mensajes
        await ask(app, f"pregunta {i}", "larga")

    seen = [m for m in model.calls[-1] if not isinstance(m, SystemMessage)]
    assert len(seen) <= MAX_MESSAGES
    assert isinstance(seen[0], HumanMessage)    # nunca arranca a mitad de un turno
    assert f"pregunta {MAX_MESSAGES - 1}" in text_of(seen)
    assert "pregunta 0" not in text_of(seen)
    # El estado guardado conserva todo: solo se recorta lo que ve el modelo.
    stored = (await app.aget_state({"configurable": {"thread_id": "larga"}})).values["messages"]
    assert len(stored) == 2 * MAX_MESSAGES


async def test_un_turno_largo_nunca_deja_al_modelo_sin_contexto():
    # 25 herramientas en paralelo: el turno solo ya supera MAX_MESSAGES.
    calls = [
        {"name": "buscar_pedidos", "args": {"cliente_id": 102}, "id": f"c{i}"}
        for i in range(25)
    ]
    model = ScriptedModel(replies=[
        AIMessage(content="", tool_calls=calls),
        AIMessage(content="Listo."),
    ])
    app = build_graph(model, MemorySaver())

    turn = await ask(app, "pedidos del cliente 102, 25 veces", "t1")

    seen = [m for m in model.calls[1] if not isinstance(m, SystemMessage)]
    assert isinstance(seen[0], HumanMessage)
    assert len(tool_messages(seen)) == 25
    assert final_text(turn) == "Listo."


async def test_el_modelo_recibe_las_instrucciones_del_sistema():
    model = ScriptedModel(replies=[AIMessage(content="ok")])
    app = build_graph(model, MemorySaver())

    await ask(app, "hola", "t1")

    assert isinstance(model.calls[0][0], SystemMessage)


# --- Configuración del modelo ---

def test_proveedor_no_soportado(monkeypatch):
    with pytest.raises(ValueError, match="gemini"):
        build_model("gemini")


def test_falta_la_clave_del_proveedor(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        build_model("anthropic")


def test_con_clave_se_crea_el_modelo(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "clave-de-prueba")
    monkeypatch.delenv("LLM_MODEL", raising=False)

    assert build_model("anthropic").model.startswith("claude")


# --- Traza ---

def test_la_traza_describe_el_ciclo_react():
    messages = [
        HumanMessage(content="¿Cuántos pedidos tuvo el cliente 102?"),
        tool_call("buscar_pedidos", "c1", cliente_id=102),
        ToolMessage(content='{"pedidos": 3, "total": 14500}', tool_call_id="c1", name="buscar_pedidos"),
        AIMessage(content="Tuvo 3 pedidos por $14.500."),
    ]

    trace = messages_to_trace(messages)

    assert [step["tipo"] for step in trace] == [
        "usuario", "decide_herramienta", "herramienta_devuelve", "respuesta",
    ]
    assert trace[1]["argumentos"] == {"cliente_id": 102}
    assert trace[2]["resultado"] == {"pedidos": 3, "total": 14500}
    log = format_trace(trace)
    assert "Usuario: " in log
    assert "buscar_pedidos(cliente_id=102)" in log
    assert '"pedidos": 3' in log
    assert "Respuesta: Tuvo 3 pedidos por $14.500." in log


# --- Traza: el texto que escribe el modelo junto con el pedido de herramienta ---

def test_la_traza_conserva_el_razonamiento_escrito_antes_de_la_herramienta():
    thinking = AIMessage(
        content="Voy a buscar los pedidos del cliente.",
        tool_calls=[{"name": "buscar_pedidos", "args": {"cliente_id": 102}, "id": "c1"}],
    )

    trace = messages_to_trace([thinking])

    assert [step["tipo"] for step in trace] == ["piensa", "decide_herramienta"]
    assert "El agente piensa: Voy a buscar los pedidos del cliente." in format_trace(trace)


# --- Demo completa (con modelo guionado) ---

async def test_la_demo_guarda_la_traza_en_json_y_en_log(tmp_path):
    replies = [AIMessage(content="ok")] * len(DEMO_QUESTIONS)
    model = ScriptedModel(replies=replies)

    await run_demo(model, tmp_path / "db.sqlite", tmp_path, thread_id="demo")

    trace = json.loads((tmp_path / "trace_example.json").read_text(encoding="utf-8"))
    assert trace["thread_id"] == "demo"
    assert [t["pregunta"] for t in trace["turnos"]] == DEMO_QUESTIONS
    assert "Usuario: " in (tmp_path / "trace_example.log").read_text(encoding="utf-8")


async def test_si_una_pregunta_supera_el_limite_la_demo_sigue_y_lo_registra(tmp_path):
    model = ScriptedModel(replies=[
        AIMessage(content="ok"),                                   # pregunta 1
        *[tool_call("buscar_pedidos", f"c{i}", cliente_id=102) for i in range(RECURSION_LIMIT)],
    ])

    await run_demo(model, tmp_path / "db.sqlite", tmp_path, thread_id="demo")

    trace = json.loads((tmp_path / "trace_example.json").read_text(encoding="utf-8"))
    assert len(trace["turnos"]) == len(DEMO_QUESTIONS)
    assert trace["turnos"][0]["pasos"][-1] == {"tipo": "respuesta", "contenido": "ok"}
    assert trace["turnos"][1]["pasos"][-1]["tipo"] == "error"
    assert "límite" in format_trace(trace["turnos"][1]["pasos"])


class FailingModel(ScriptedModel):
    def _generate(self, *args, **kwargs):
        if self.position >= 1:
            raise RuntimeError("API caída")
        return super()._generate(*args, **kwargs)


async def test_si_falla_la_api_se_guardan_los_turnos_ya_completados(tmp_path):
    model = FailingModel(replies=[AIMessage(content="ok")])

    with pytest.raises(RuntimeError, match="API caída"):
        await run_demo(model, tmp_path / "db.sqlite", tmp_path, thread_id="demo")

    trace = json.loads((tmp_path / "trace_example.json").read_text(encoding="utf-8"))
    assert [t["pregunta"] for t in trace["turnos"]] == DEMO_QUESTIONS[:1]


def test_una_pregunta_vacia_es_un_error_de_uso(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["   "])

    assert exit_info.value.code == 2
    assert "vacía" in capsys.readouterr().err
