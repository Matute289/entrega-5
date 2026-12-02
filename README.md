# Entrega 5 — Agente de razonamiento cíclico con memoria persistente

Agente de **LangGraph** que responde preguntas sobre pedidos de clientes. Decide solo cuándo usar sus herramientas (ciclo ReAct: pensar → actuar → observar), se recupera de errores de las herramientas y **recuerda la conversación** aunque cierres el programa (memoria en SQLite).

Los pedidos son una base de datos **simulada** (`tools.py`).

## Cómo cumple la consigna

| Criterio | Cómo |
|---|---|
| **Autonomía** | `tools_condition` decide si ir a las herramientas o terminar. No hay `if/else` manuales. |
| **Ciclo de retorno** | El resultado de la herramienta (también los errores) vuelve al modelo. Con un cliente inexistente pide aclarar; con argumentos inválidos, `ToolNode` devuelve el error como texto y el modelo corrige. |
| **Resiliencia de estado** | `SqliteSaver` + `thread_id`: cada conversación conserva su historial, incluso entre ejecuciones del programa. |
| **Código limpio** | Python 3.12, type hints y `asyncio` (`async def`, `ainvoke`, `AsyncSqliteSaver`). |

Además: `recursion_limit = 10` en cada pregunta (techo de pasos) y recorte del historial que ve el modelo (últimos 20 mensajes), para que el contexto no crezca sin control. El estado guarda todo; solo se recorta lo que se le manda al modelo.

## Estructura

| Archivo | Qué hace |
|---|---|
| `tools.py` | 2 herramientas con `@tool` y descripciones largas: `buscar_pedidos` y `obtener_detalle_pedido`. |
| `agent.py` | `AgentState` (hereda de `MessagesState`), el grafo (`agent` + `tools`), el modelo y la función `ask`. |
| `traza.py` | Convierte los mensajes en la traza del ciclo ReAct. |
| `main.py` | Demo de 4 preguntas (guarda la traza) y modo de una pregunta con `--thread`. |
| `trace_example.json` / `trace_example.log` | **Traza de ejecución real** de la demo. |
| `test_tools.py`, `test_agent.py` | Tests automáticos (no necesitan clave). |

```
START → agent ──(¿pidió una herramienta?)──→ tools
          ↑                                    │
          └────────────────────────────────────┘      (si no pidió: END)
```

## Cómo levantar el entorno

Requiere **Python 3.12+**.

```bash
python3.12 -m venv .venv          # o: uv venv --python 3.12 --seed .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # y completar la clave del proveedor
```

| Variable (`.env`) | Descripción |
|---|---|
| `LLM_PROVIDER` | `anthropic` (por defecto) u `openai`. |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | Clave del proveedor elegido. **No se sube al repositorio** (`.env` está en `.gitignore`). |
| `LLM_MODEL` | Opcional. Por defecto `claude-haiku-5-5` (Anthropic) o `gpt-4o-mini` (OpenAI). |

## Uso

```bash
# Demo: una conversación de 4 preguntas; imprime y guarda la traza
python main.py

# Una pregunta dentro de una conversación; con el mismo --thread recuerda lo anterior
python main.py "¿Cuántos pedidos tuvo el cliente 102?" --thread cliente-102
python main.py "¿Y el último?" --thread cliente-102       # ← recuerda al cliente 102
```

La memoria queda en `checkpoints.db` (no se sube al repositorio). Otro `--thread` es otra conversación, sin historial.

## La demo

| # | Pregunta | Qué prueba |
|---|---|---|
| 1 | ¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total? | Autonomía: elige la herramienta y arma la respuesta. |
| 2 | ¿Y el último? ¿Qué productos incluía? | Memoria: nunca se vuelve a decir "cliente 102". |
| 3 | Ahora lo mismo para el cliente 205: ¿qué incluía su último pedido? | **Razonamiento multi-paso**: primero busca los pedidos y después el detalle del último (la herramienta se llama al menos 2 veces). |
| 4 | ¿Y el cliente 999? | Ciclo de retorno: la herramienta devuelve un error y el agente lo lee. |

## Pruebas automáticas

```bash
pytest
```

Usan un modelo simulado que responde un guion fijo, así que no hacen falta claves ni internet. Cubren: el ciclo ReAct, las dos llamadas seguidas, los errores devueltos al modelo, el límite de pasos, la memoria (incluso reabriendo la base de datos como si se reiniciara el programa), el recorte del historial y la traza.
