
"""
Proyecto: Optimización de Riego con Enjambre de Partículas
Región de estudio: Guasave, Sinaloa
Este programa usa PSO para encontrar una distribución
conveniente de 10 sensores de humedad, considerando los datos
de humedad, cultivo, elevación y salinidad.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pyswarms as ps
from pathlib import Path


# ---------------------------------------------------------
# 1. CONFIGURACIÓN DEL PROYECTO
# ---------------------------------------------------------

ARCHIVO_DATOS = Path("datos_agricolas_preparados.csv")

CANTIDAD_SENSORES = 10
NUM_PARTICULAS = 30
ITERACIONES = 200

# Parámetros propios del algoritmo PSO
OPCIONES_PSO = {
    "c1": 1.5,
    "c2": 1.5,
    "w": 0.7
}

# Semilla para repetir la inicialización aleatoria
SEMILLA = 42


# ---------------------------------------------------------
# 2. CARGAR LOS DATOS
# ---------------------------------------------------------

def cargar_datos():

    if not ARCHIVO_DATOS.exists():
        raise FileNotFoundError(
            "No se encontró el archivo datos_agricolas_preparados.csv"
        )

    datos = pd.read_csv(ARCHIVO_DATOS)

    columnas_necesarias = [
        "cultivo",
        "latitud",
        "longitud",
        "x_m",
        "y_m",
        "peso"
    ]

    for columna in columnas_necesarias:
        if columna not in datos.columns:
            raise ValueError(
                f"Falta la columna necesaria: {columna}"
            )

    if datos[columnas_necesarias].isnull().any().any():
        raise ValueError("Existen valores vacíos en los datos.")

    if (datos["peso"] < 0).any():
        raise ValueError("Se encontraron pesos negativos.")

    if datos.empty:
        raise ValueError("El archivo no contiene registros.")

    print("DATOS CARGADOS CORRECTAMENTE")
    print("----------------------------")
    print(f"Registros agrícolas: {len(datos)}")

    return datos


# ---------------------------------------------------------
# 3. FUNCIÓN OBJETIVO
# ---------------------------------------------------------

def funcion_objetivo(posiciones, puntos, pesos):

    """
    Evalúa las distribuciones de sensores.

    Cada fila de posiciones representa una partícula.
    Cada partícula contiene las coordenadas de 10 sensores.

    El resultado es la distancia ponderada promedio
    de cada punto agrícola a su sensor más cercano.
    """

    cantidad_particulas = posiciones.shape[0]

    # Convertir las 20 dimensiones en 10 parejas de coordenadas.
    sensores = posiciones.reshape(
        cantidad_particulas,
        CANTIDAD_SENSORES,
        2
    )

    # Calcular las distancias entre puntos y sensores.
    diferencias = (
        puntos[None, :, None, :] -
        sensores[:, None, :, :]
    )

    distancias = np.sqrt(
        np.sum(diferencias ** 2, axis=3)
    )

    # Identificar el sensor más cercano a cada punto.
    distancias_minimas = np.min(distancias, axis=2)

    # Calcular la función objetivo para cada partícula.
    resultados = np.sum(
        distancias_minimas * pesos[None, :],
        axis=1
    ) / np.sum(pesos)

    return resultados


# ---------------------------------------------------------
# 4. CONVERSIÓN DE COORDENADAS
# ---------------------------------------------------------

def convertir_a_coordenadas_geograficas(
    x_m, y_m, latitud_origen, longitud_origen
):

    """
    Convierte las coordenadas locales en metros
    nuevamente a latitud y longitud aproximadas.
    """

    radio_tierra = 6371000

    latitud_rad = np.radians(latitud_origen)

    latitud = latitud_origen + np.degrees(
        y_m / radio_tierra
    )

    longitud = longitud_origen + np.degrees(
        x_m / (radio_tierra * np.cos(latitud_rad))
    )

    return latitud, longitud


# ---------------------------------------------------------
# 5. CONFIGURAR LOS LÍMITES DEL ESPACIO DE BÚSQUEDA
# ---------------------------------------------------------

def configurar_limites(datos):

    # Límites obtenidos de las coordenadas de los registros.
    minimo_x = datos["x_m"].min()
    maximo_x = datos["x_m"].max()

    minimo_y = datos["y_m"].min()
    maximo_y = datos["y_m"].max()

    # Cada sensor necesita un límite para X y otro para Y.
    limites_minimos = np.tile(
        [minimo_x, minimo_y],
        CANTIDAD_SENSORES
    )

    limites_maximos = np.tile(
        [maximo_x, maximo_y],
        CANTIDAD_SENSORES
    )

    return (limites_minimos, limites_maximos)


# ---------------------------------------------------------
# 6. EJECUTAR EL ALGORITMO PSO
# ---------------------------------------------------------

def ejecutar_pso(datos):

    puntos = datos[["x_m", "y_m"]].to_numpy()
    pesos = datos["peso"].to_numpy()

    limites = configurar_limites(datos)

    # Fijar la semilla para reproducir la inicialización.
    np.random.seed(SEMILLA)

    # Crear el optimizador de enjambre global.
    optimizador = ps.single.GlobalBestPSO(
        n_particles=NUM_PARTICULAS,
        dimensions=CANTIDAD_SENSORES * 2,
        options=OPCIONES_PSO,
        bounds=limites
    )

    print("\nINICIANDO OPTIMIZACIÓN PSO")
    print("--------------------------")

    mejor_costo, mejor_posicion = optimizador.optimize(
        funcion_objetivo,
        iters=ITERACIONES,
        puntos=puntos,
        pesos=pesos
    )

    # Convertir la solución en 10 parejas de coordenadas.
    sensores = mejor_posicion.reshape(
        CANTIDAD_SENSORES,
        2
    )

    print("\nOPTIMIZACIÓN TERMINADA")
    print("----------------------")
    print(f"Mejor distancia ponderada: {mejor_costo:.2f} metros")

    return sensores, mejor_costo, optimizador


# ---------------------------------------------------------
# 7. GUARDAR LAS UBICACIONES DE LOS SENSORES
# ---------------------------------------------------------

def guardar_resultados(sensores, datos):

    # Recuperar el origen geográfico utilizado anteriormente.
    latitud_origen = datos["latitud"].mean()
    longitud_origen = datos["longitud"].mean()

    latitudes, longitudes = convertir_a_coordenadas_geograficas(
        sensores[:, 0],
        sensores[:, 1],
        latitud_origen,
        longitud_origen
    )

    resultados = pd.DataFrame({
        "sensor": range(1, CANTIDAD_SENSORES + 1),
        "x_m": sensores[:, 0],
        "y_m": sensores[:, 1],
        "latitud": latitudes,
        "longitud": longitudes
    })

    resultados.to_csv(
        "ubicaciones_sensores_pso.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nUBICACIONES RECOMENDADAS")
    print("------------------------")
    print(resultados.to_string(index=False))

    print("\nArchivo generado: ubicaciones_sensores_pso.csv")

    return resultados


# ---------------------------------------------------------
# 8. GENERAR GRÁFICA DE UBICACIÓN
# ---------------------------------------------------------

def graficar_sensores(datos, resultados):

    marcadores = {
        "Maíz": "o",
        "Chile": "^",
        "Tomate": "s"
    }

    plt.figure(figsize=(10, 7))

    # Mostrar los puntos agrícolas según su cultivo.
    for cultivo, grupo in datos.groupby("cultivo"):

        plt.scatter(
            grupo["x_m"],
            grupo["y_m"],
            marker=marcadores[cultivo],
            label=cultivo,
            alpha=0.7
        )

    # Mostrar las ubicaciones obtenidas por PSO.
    plt.scatter(
        resultados["x_m"],
        resultados["y_m"],
        marker="*",
        s=250,
        color="red",
        edgecolors="black",
        label="Sensores PSO"
    )

    # Identificar cada sensor con su número.
    for _, sensor in resultados.iterrows():

        plt.annotate(
            str(int(sensor["sensor"])),
            (sensor["x_m"], sensor["y_m"]),
            xytext=(5, 5),
            textcoords="offset points"
        )

    plt.title("Distribución optimizada de sensores - Guasave")
    plt.xlabel("Coordenada X (metros)")
    plt.ylabel("Coordenada Y (metros)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "distribucion_sensores_pso.png",
        dpi=300
    )

    plt.show()


# ---------------------------------------------------------
# 9. GRAFICAR EL COMPORTAMIENTO DE PSO
# ---------------------------------------------------------

def graficar_convergencia(optimizador):

    historial = optimizador.cost_history

    plt.figure(figsize=(9, 5))

    plt.plot(historial)

    plt.title("Convergencia del algoritmo PSO")
    plt.xlabel("Iteraciones")
    plt.ylabel("Mejor distancia ponderada (metros)")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "convergencia_pso.png",
        dpi=300
    )

    plt.show()


# ---------------------------------------------------------
# 10. PROGRAMA PRINCIPAL
# ---------------------------------------------------------

def main():

    datos = cargar_datos()

    sensores, mejor_costo, optimizador = ejecutar_pso(datos)

    resultados = guardar_resultados(sensores, datos)

    graficar_sensores(datos, resultados)

    graficar_convergencia(optimizador)

    print("\nPROYECTO PSO FINALIZADO")
    print("-----------------------")
    print(f"Sensores optimizados: {len(resultados)}")
    print(f"Mejor evaluación: {mejor_costo:.2f} metros")


if __name__ == "__main__":
    main()
