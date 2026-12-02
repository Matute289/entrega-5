"""
Programa principal.

    python main.py                            # demo: conversación de 4 preguntas + traza
    python main.py "¿Y el último?" --thread a # una pregunta dentro de la conversación "a"

La memoria se guarda en checkpoints.db: preguntando de nuevo con el mismo
--thread, el agente recuerda lo anterior aunque hayas cerrado el programa.
"""

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError

from agent import RECURSION_LIMIT, ask, build_graph, build_model, final_text
from traza import format_trace, messages_to_trace

HERE = Path(__file__).parent
CHECKPOINT_DB = HERE / "checkpoints.db"

# Una sola conversación que prueba todo:
#  1. una herramienta, 2. memoria ("¿y el último?"), 3. razonamiento multi-paso
#  (buscar los pedidos y después el detalle del último), 4. un error de la herramienta.
DEMO_QUESTIONS = [
    "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?",
    "¿Y el último? ¿Qué productos incluía?",
    "Ahora lo mismo para el cliente 205: ¿qué incluía su último pedido?",
    "¿Y el cliente 999?",
]


async def run_demo(
    model: BaseChatModel,
    db_path: Path = CHECKPOINT_DB,
    out_dir: Path = HERE,
    thread_id: str | None = None,
) -> None:
    """Corre la conversación de demo y guarda la traza (JSON y log) en out_dir."""
    thread_id = thread_id or f"demo-{datetime.now():%Y%m%d-%H%M%S}"
    turnos: list[dict] = []

    try:
        async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
            app = build_graph(model, saver)
            for question in DEMO_QUESTIONS:
                try:
                    trace = messages_to_trace(await ask(app, question, thread_id))
                except GraphRecursionError:
                    # Se registra y la demo sigue con la pregunta siguiente.
                    trace = [{
                        "tipo": "usuario", "contenido": question,
                    }, {
                        "tipo": "error",
                        "contenido": f"El agente superó el límite de {RECURSION_LIMIT} "
                        "pasos sin llegar a una respuesta.",
                    }]
                turnos.append({"pregunta": question, "pasos": trace})
                print(format_trace(trace), end="\n\n")
    finally:
        # Aunque falle la API a mitad de camino, no se pierden los turnos ya hechos.
        if turnos:
            save_trace(turnos, thread_id, out_dir)


def save_trace(turnos: list[dict], thread_id: str, out_dir: Path) -> None:
    (out_dir / "trace_example.json").write_text(
        json.dumps({"thread_id": thread_id, "turnos": turnos}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log = "\n\n".join(format_trace(t["pasos"]) for t in turnos)
    (out_dir / "trace_example.log").write_text(log + "\n", encoding="utf-8")
    print(f"Traza guardada en {out_dir / 'trace_example.json'} y trace_example.log")


async def run_question(model: BaseChatModel, question: str, thread_id: str) -> None:
    async with AsyncSqliteSaver.from_conn_string(str(CHECKPOINT_DB)) as saver:
        app = build_graph(model, saver)
        try:
            turn = await ask(app, question, thread_id)
        except GraphRecursionError:
            print("El agente superó el límite de pasos sin llegar a una respuesta.")
            return
        print(final_text(turn))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Agente de pedidos con LangGraph")
    parser.add_argument("question", nargs="?", help="pregunta (sin pregunta: corre la demo)")
    parser.add_argument("--thread", default=None, help="id de la conversación (thread_id)")
    args = parser.parse_args(argv)
    if args.question is not None and not args.question.strip():
        parser.error("la pregunta no puede estar vacía")

    load_dotenv(HERE / ".env")
    try:
        model = build_model()
    except ValueError as error:
        raise SystemExit(f"Error de configuración: {error}")

    try:
        if args.question is not None:
            asyncio.run(run_question(model, args.question, args.thread or "default"))
        else:
            asyncio.run(run_demo(model, thread_id=args.thread))
    except Exception as error:   # clave inválida, sin red, límite de uso...
        raise SystemExit(f"Error al consultar el modelo: {type(error).__name__}: {str(error)[:300]}")


if __name__ == "__main__":
    main()
