import pytest
from pydantic import ValidationError

from tools import PEDIDOS, TOOLS, buscar_pedidos, obtener_detalle_pedido


async def test_buscar_pedidos_devuelve_cantidad_total_e_ids():
    result = await buscar_pedidos.ainvoke({"cliente_id": 102})

    assert result == {
        "cliente_id": 102,
        "pedidos": 3,
        "total": 14500,
        "ids_pedidos": [1001, 1005, 1009],
    }


async def test_cliente_inexistente_devuelve_error_como_dato():
    result = await buscar_pedidos.ainvoke({"cliente_id": 999})

    assert "999" in result["error"]
    assert "verifique" in result["error"].lower()


async def test_detalle_del_pedido_trae_productos_y_total():
    result = await obtener_detalle_pedido.ainvoke({"pedido_id": 2004})

    assert result["pedido_id"] == 2004
    assert result["total"] == 9300
    assert [p["producto"] for p in result["productos"]] == [
        "Webcam HD",
        "Soporte para notebook",
    ]


async def test_pedido_inexistente_devuelve_error_como_dato():
    result = await obtener_detalle_pedido.ainvoke({"pedido_id": 7})

    assert "7" in result["error"]


@pytest.mark.parametrize("bad_id", [0, -5, "abc"])
async def test_el_contrato_rechaza_ids_invalidos(bad_id):
    with pytest.raises(ValidationError):
        await buscar_pedidos.ainvoke({"cliente_id": bad_id})


def test_las_herramientas_tienen_descripcion_para_el_modelo():
    assert {t.name for t in TOOLS} == {"buscar_pedidos", "obtener_detalle_pedido"}
    for t in TOOLS:
        # El modelo elige la herramienta leyendo SOLO esta descripción.
        assert len(t.description) > 150, t.name
        assert t.coroutine is not None, f"{t.name} debería ser async"


def test_cada_descripcion_dice_cuando_usarla_y_cuando_no():
    for t in TOOLS:
        assert "Usala" in t.description and "No la uses" in t.description, t.name


async def test_el_ultimo_pedido_es_el_de_fecha_mas_reciente_aunque_su_id_sea_menor(monkeypatch):
    monkeypatch.setitem(
        PEDIDOS, 1002,
        {"cliente": 102, "fecha": "2025-04-01", "productos": [("Parlante", 1, 3000)]},
    )

    result = await buscar_pedidos.ainvoke({"cliente_id": 102})

    assert result["ids_pedidos"] == [1001, 1005, 1009, 1002]
