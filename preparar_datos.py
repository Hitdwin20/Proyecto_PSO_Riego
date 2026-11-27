"""
Preparación de los datos agrícolas para el proyecto de optimización de riego con PSO.

1. Lee los registros extraídos del documento de referencia
2. Revisa valores faltantes y rangos básicos
3. Convierte latitud y longitud a coordenadas locales aproximadas en metros
4. Normaliza humedad, elevación y salinidad
5. Calcula un peso para cada punto, equilibrando la participación de los cultivos
6. cra CSV 
"""

from pathlib import Path
import numpy as np
import pandas as pd

ARCHIVO_ENTRADA = Path("datos_agricolas_guasave.csv")
ARCHIVO_SALIDA = Path("datos_agricolas_preparados.csv")

COLUMNAS_NUMERICAS = [
    "humedad_pct", "elevacion_m", "salinidad_ds_m",
    "temperatura_c", "latitud", "longitud"
]
CULTIVOS_ESPERADOS = {"Maíz", "Chile", "Tomate"}


def normalizar_entre_cero_y_uno(serie):
    """Normaliza una columna usando sus valores mínimo y máximo."""
    minimo = serie.min()
    maximo = serie.max()

    if maximo == minimo:
        return pd.Series(0.0, index=serie.index)

    return (serie - minimo) / (maximo - minimo)


def convertir_coordenadas_a_metros(latitud, longitud):
    """
    Convierte coordenadas geográficas a un sistema local aproximado.
    El origen se coloca en el promedio de las coordenadas.
    Es una aproximación adecuada para visualizar y calcular distancias
    dentro de la zona pequeña cubierta por estos registros.
    """
    radio_tierra = 6371000  # metros
    latitud_origen = np.radians(latitud.mean())
    longitud_origen = np.radians(longitud.mean())

    latitud_rad = np.radians(latitud)
    longitud_rad = np.radians(longitud)

    x_m = radio_tierra * (longitud_rad - longitud_origen) * np.cos(latitud_origen)
    y_m = radio_tierra * (latitud_rad - latitud_origen)

    return x_m, y_m


def preparar_datos():
    if not ARCHIVO_ENTRADA.exists():
        raise FileNotFoundError(
            f"No se encontró {ARCHIVO_ENTRADA}. "
            "Coloca este archivo en la misma carpeta que el programa."
        )

    datos = pd.read_csv(ARCHIVO_ENTRADA)

    columnas_requeridas = {
        "humedad_pct", "cultivo", "elevacion_m", "salinidad_ds_m",
        "temperatura_c", "latitud", "longitud"
    }
    faltantes = columnas_requeridas - set(datos.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas necesarias: {sorted(faltantes)}")

    # Convertir las columnas numéricas y limpiar espacios en los cultivos.
    for columna in COLUMNAS_NUMERICAS:
        datos[columna] = pd.to_numeric(datos[columna], errors="coerce")

    datos["cultivo"] = datos["cultivo"].astype(str).str.strip().str.title()

    # Revisar valores vacíos o no numéricos.
    if datos[list(columnas_requeridas)].isnull().any().any():
        filas = datos[datos[list(columnas_requeridas)].isnull().any(axis=1)].index + 2
        raise ValueError(
            "Hay datos vacíos o no numéricos en las filas: "
            + ", ".join(map(str, filas))
        )

    if not set(datos["cultivo"].unique()).issubset(CULTIVOS_ESPERADOS):
        raise ValueError("Se encontró un cultivo distinto de Maíz, Chile o Tomate.")

    if not datos["humedad_pct"].between(0, 100).all():
        raise ValueError("Hay porcentajes de humedad fuera del rango de 0 a 100.")

    if (datos["salinidad_ds_m"] < 0).any():
        raise ValueError("Se encontraron valores de salinidad negativos.")

    if datos[["latitud", "longitud"]].duplicated().any():
        print("Aviso: existen coordenadas repetidas en los registros.")

    # Convertir latitud y longitud a metros para calcular distancias.
    datos["x_m"], datos["y_m"] = convertir_coordenadas_a_metros(
        datos["latitud"], datos["longitud"]
    )

    # Variables normalizadas para construir el peso de cada punto.
    rango_humedad = datos["humedad_pct"].max() - datos["humedad_pct"].min()
    rango_elevacion = datos["elevacion_m"].max() - datos["elevacion_m"].min()

    if rango_humedad == 0 or rango_elevacion == 0:
        raise ValueError("No se puede normalizar una variable sin variación.")

    datos["humedad_norm"] = (
        (datos["humedad_pct"] - datos["humedad_pct"].mean()).abs()
        / rango_humedad
    )
    datos["elevacion_norm"] = (
        (datos["elevacion_m"] - datos["elevacion_m"].mean()).abs()
        / rango_elevacion
    )
    datos["salinidad_norm"] = normalizar_entre_cero_y_uno(
        datos["salinidad_ds_m"]
    )

    # Todos los puntos tienen una importancia base de 1.
    datos["importancia"] = (
        1 + datos["humedad_norm"]
        + datos["elevacion_norm"]
        + datos["salinidad_norm"]
    )

    # Cada cultivo aporta un tercio del peso total.
    cantidad_cultivos = len(CULTIVOS_ESPERADOS)
    suma_por_cultivo = datos.groupby("cultivo")["importancia"].transform("sum")
    datos["peso"] = datos["importancia"] / (
        cantidad_cultivos * suma_por_cultivo
    )

    # Guardar datos preparados.
    datos.to_csv(ARCHIVO_SALIDA, index=False, encoding="utf-8-sig")

    print("\\nPREPARACIÓN TERMINADA")
    print("----------------------")
    print(f"Registros procesados: {len(datos)}")
    print("\\nCantidad de registros por cultivo:")
    print(datos["cultivo"].value_counts().to_string())
    print("\\nSuma de pesos por cultivo (debe ser cercana a 0.3333):")
    print(datos.groupby("cultivo")["peso"].sum().to_string())
    print(f"\\nArchivo generado: {ARCHIVO_SALIDA}")
    print("\\nRango de coordenadas locales:")
    print(f"X: {datos['x_m'].min():.2f} a {datos['x_m'].max():.2f} metros")
    print(f"Y: {datos['y_m'].min():.2f} a {datos['y_m'].max():.2f} metros")


if __name__ == "__main__":
    preparar_datos()
