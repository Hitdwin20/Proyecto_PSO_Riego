"""
Pruebas funcionales del proyecto de optimización de riego con PSO.


"""

import numpy as np
import pandas as pd
import pyswarms as ps

from optimizar_sensores_pso import (
    cargar_datos,
    funcion_objetivo,
    configurar_limites,
    CANTIDAD_SENSORES,
    NUM_PARTICULAS,
    ITERACIONES,
    OPCIONES_PSO,
    SEMILLA
)


# ---------------------------------------------------------
# CREAR PESOS PARA CADA ESCENARIO
# ---------------------------------------------------------

def crear_pesos(datos, escenario):

    pesos_base = datos["peso"].to_numpy()

    # Variables normalizadas que ya fueron calculadas
    humedad = datos["humedad_norm"].to_numpy()
    elevacion = datos["elevacion_norm"].to_numpy()
    salinidad = datos["salinidad_norm"].to_numpy()

    if escenario == "normal":
        pesos = pesos_base

    elif escenario == "humedad":
        pesos = pesos_base * (1 + 0.8 * humedad)

    elif escenario == "topografia":
        pesos = pesos_base * (1 + 0.8 * elevacion)

    elif escenario == "salinidad":
        pesos = pesos_base * (1 + 0.8 * salinidad)

    else:
        raise ValueError("Escenario no reconocido.")

    return pesos


# ---------------------------------------------------------
# EJECUTAR UNA PRUEBA
# ---------------------------------------------------------

def ejecutar_prueba(datos, nombre_escenario):

    puntos = datos[["x_m", "y_m"]].to_numpy()

    pesos = crear_pesos(
        datos,
        nombre_escenario
    )

    limites = configurar_limites(datos)

    # Mantener la misma semilla para comparar
    # las configuraciones bajo condiciones similares.
    np.random.seed(SEMILLA)

    optimizador = ps.single.GlobalBestPSO(
        n_particles=NUM_PARTICULAS,
        dimensions=CANTIDAD_SENSORES * 2,
        options=OPCIONES_PSO,
        bounds=limites
    )

    mejor_costo, mejor_posicion = optimizador.optimize(
        funcion_objetivo,
        iters=ITERACIONES,
        puntos=puntos,
        pesos=pesos
    )

    return mejor_costo, mejor_posicion, optimizador


# ---------------------------------------------------------
# PROGRAMA PRINCIPAL
# ---------------------------------------------------------

def main():

    datos = cargar_datos()

    escenarios = [
        ("normal", "Condiciones normales"),
        ("humedad", "Mayor variabilidad de humedad"),
        ("topografia", "Mayor influencia de topografía"),
        ("salinidad", "Mayor influencia de salinidad")
    ]

    resultados = []

    print("\n")
    print("=" * 60)
    print("PRUEBAS FUNCIONALES DEL ALGORITMO PSO")
    print("=" * 60)

    for nombre, descripcion in escenarios:

        print("\n--------------------------------------------")
        print(f"PRUEBA: {descripcion}")
        print("--------------------------------------------")

        costo, posicion, optimizador = ejecutar_prueba(
            datos,
            nombre
        )

        resultados.append({
            "Configuracion": descripcion,
            "Sensores": CANTIDAD_SENSORES,
            "Particulas": NUM_PARTICULAS,
            "Iteraciones": ITERACIONES,
            "Mejor_costo_m": costo
        })

        print(f"Mejor costo encontrado: {costo:.2f} metros")

        # Comprobar que la solución tenga 10 sensores.
        sensores = posicion.reshape(
            CANTIDAD_SENSORES,
            2
        )

        print(f"Sensores obtenidos: {len(sensores)}")

        # Revisar si el algoritmo mejoró durante las iteraciones.
        historial = optimizador.cost_history

        costo_inicial = historial[0]
        costo_final = historial[-1]

        print(f"Costo primera iteración: {costo_inicial:.2f}")
        print(f"Costo última iteración: {costo_final:.2f}")

        if costo_final <= costo_inicial:
            print("Resultado: el costo mejoró o se mantuvo.")
        else:
            print("Resultado: revisar comportamiento del escenario.")

    # -----------------------------------------------------
    # GUARDAR RESULTADOS
    # -----------------------------------------------------

    tabla_resultados = pd.DataFrame(resultados)

    tabla_resultados.to_csv(
        "resultados_pruebas_pso.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n")
    print("=" * 60)
    print("RESUMEN DE LAS PRUEBAS")
    print("=" * 60)

    print(tabla_resultados.to_string(index=False))

    print("\nArchivo generado:")
    print("resultados_pruebas_pso.csv")


if __name__ == "__main__":
    main()