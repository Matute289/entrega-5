"""
Herramientas del agente: una "base de datos de pedidos" simulada.

El modelo decide qué herramienta usar leyendo SOLO su nombre y su descripción,
así que las descripciones son largas a propósito: dicen qué hace, cuándo usarla,
cuándo NO usarla y qué devuelve. Los errores se devuelven como datos (no como
excepciones) para que el agente pueda leerlos y decidir cómo seguir.
"""

from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field

# Pedidos simulados: id de pedido -> datos. Los productos son (nombre, cantidad, precio).
PEDIDOS: dict[int, dict[str, Any]] = {
    1001: {"cliente": 102, "fecha": "2025-01-15", "productos": [("Teclado mecánico", 1, 4500)]},
    1005: {"cliente": 102, "fecha": "2025-02-20", "productos": [("Mouse inalámbrico", 2, 2500)]},
    1009: {"cliente": 102, "fecha": "2025-03-28", "productos": [("Auriculares con micrófono", 1, 5000)]},
    2001: {"cliente": 205, "fecha": "2025-02-02", "productos": [("Cable HDMI", 3, 800)]},
    2004: {
        "cliente": 205,
        "fecha": "2025-03-10",
        "productos": [("Webcam HD", 1, 6200), ("Soporte para notebook", 1, 3100)],
    },
}


def total_del_pedido(pedido: dict[str, Any]) -> int:
    return sum(cantidad * precio for _, cantidad, precio in pedido["productos"])


class BuscarPedidosInput(BaseModel):
    cliente_id: int = Field(
        ge=1, description="Número de cliente, entero positivo. Ejemplo: 102."
    )


class DetallePedidoInput(BaseModel):
    pedido_id: int = Field(
        ge=1,
        description="Número de pedido, entero positivo. Se obtiene de buscar_pedidos. Ejemplo: 1009.",
    )


@tool(args_schema=BuscarPedidosInput)
async def buscar_pedidos(cliente_id: int) -> dict[str, Any]:
    """Busca en la base de datos de pedidos todo lo que compró un cliente.

    Usala cuando el usuario pregunte cuántos pedidos hizo un cliente, cuánto
    gastó en total, o cuando necesites saber qué pedidos tiene para después
    consultar uno puntual. Hace falta el número de cliente.

    No la uses para ver qué productos tiene un pedido: para eso está
    obtener_detalle_pedido. Tampoco para clientes cuyo número no se conoce:
    en ese caso pedile el número al usuario.

    Devuelve el cliente, la cantidad de pedidos, el total gastado en pesos y
    la lista de números de pedido, ordenada por fecha del más viejo al más
    reciente (el último de la lista es el pedido más nuevo). Si el cliente no existe devuelve un
    campo "error" con la explicación.
    """
    ids = sorted(
        (i for i, p in PEDIDOS.items() if p["cliente"] == cliente_id),
        key=lambda i: PEDIDOS[i]["fecha"],
    )
    if not ids:
        return {
            "error": f"Cliente {cliente_id} no encontrado. "
            "Pedile al usuario que verifique el número de cliente."
        }
    return {
        "cliente_id": cliente_id,
        "pedidos": len(ids),
        "total": sum(total_del_pedido(PEDIDOS[i]) for i in ids),
        "ids_pedidos": ids,
    }


@tool(args_schema=DetallePedidoInput)
async def obtener_detalle_pedido(pedido_id: int) -> dict[str, Any]:
    """Obtiene el detalle de UN pedido: fecha, productos, cantidades y total.

    Usala cuando el usuario quiera saber qué incluía un pedido, cuánto costó
    ese pedido en particular o de cuándo es. Necesitás el número de pedido: si
    solo sabés el cliente, primero llamá a buscar_pedidos para conocer sus
    números de pedido.

    No la uses para contar pedidos ni para calcular el total de un cliente:
    para eso está buscar_pedidos.

    Devuelve el número de pedido, el cliente, la fecha, la lista de productos
    (producto, cantidad y precio unitario) y el total en pesos. Si el pedido no
    existe devuelve un campo "error" con la explicación.
    """
    pedido = PEDIDOS.get(pedido_id)
    if pedido is None:
        return {"error": f"Pedido {pedido_id} no encontrado."}
    return {
        "pedido_id": pedido_id,
        "cliente_id": pedido["cliente"],
        "fecha": pedido["fecha"],
        "productos": [
            {"producto": nombre, "cantidad": cantidad, "precio_unitario": precio}
            for nombre, cantidad, precio in pedido["productos"]
        ],
        "total": total_del_pedido(pedido),
    }


TOOLS = [buscar_pedidos, obtener_detalle_pedido]
