"""Convierte los mensajes de una conversación en una traza legible del ciclo ReAct."""

import json
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage


def messages_to_trace(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Un paso por cada pregunta, pedido de herramienta, resultado y respuesta."""
    steps: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            steps.append({"tipo": "usuario", "contenido": message.text})
        elif isinstance(message, AIMessage) and message.tool_calls:
            if message.text.strip():       # el razonamiento que escribe antes de actuar
                steps.append({"tipo": "piensa", "contenido": message.text})
            for call in message.tool_calls:
                steps.append(
                    {
                        "tipo": "decide_herramienta",
                        "herramienta": call["name"],
                        "argumentos": call["args"],
                    }
                )
        elif isinstance(message, AIMessage):
            steps.append({"tipo": "respuesta", "contenido": message.text})
        elif isinstance(message, ToolMessage):
            try:
                result: Any = json.loads(message.text)
            except json.JSONDecodeError:
                result = message.text        # por ejemplo, un error de validación
            steps.append(
                {
                    "tipo": "herramienta_devuelve",
                    "herramienta": message.name,
                    "resultado": result,
                }
            )
    return steps


def format_trace(trace: list[dict[str, Any]]) -> str:
    """La traza como texto, con el formato de la consigna."""
    lines = []
    for step in trace:
        match step["tipo"]:
            case "usuario":
                lines.append(f'Usuario: "{step["contenido"]}"')
            case "piensa":
                lines.append(f"→ El agente piensa: {step['contenido']}")
            case "decide_herramienta":
                args = ", ".join(f"{k}={v!r}" for k, v in step["argumentos"].items())
                lines.append(
                    f"→ El agente decide usar la herramienta: {step['herramienta']}({args})"
                )
            case "herramienta_devuelve":
                result = json.dumps(step["resultado"], ensure_ascii=False)
                lines.append(f"→ La herramienta devuelve: {result}")
            case "respuesta":
                lines.append(f"Respuesta: {step['contenido']}")
            case "error":
                lines.append(f"Error: {step['contenido']}")
    return "\n".join(lines)
