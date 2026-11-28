
#include <iostream>
#include <vector>
#include <usearch/index.hpp>
#include <usearch/index_dense.hpp>
#include <cmath>
#include <limits>
#include <random>
#include <cstdint>
#include <algorithm>

using namespace unum::usearch;
using namespace std;

int main() {

    // 1. Crear el indice con distancia L2 al cuadrado.
    metric_punned_t metric =
        metric_punned_t::builtin(2, metric_kind_t::l2sq_k);

    index_dense_t index = index_dense_t::make(metric);
    metric_punned_t metrica_vacia(
        2,
        metric_kind_t::l2sq_k,
        scalar_kind_t::f32_k
    );

    index_dense_t indice_vacio = index_dense_t::make(metrica_vacia);
    indice_vacio.reserve(10);
    index.reserve(10);

    // 2. Insertar cinco vectores.
    vector<vector<float>> puntos = {
        {1.0f, 1.0f},  // ID 0
        {1.0f, 1.0f},  // ID 1
        {1.0f, 1.0f},  // ID 2
        {3.0f, 3.0f},  // ID 3
        {5.0f, 5.0f}   // ID 4
    };
    for (size_t i = 0; i < puntos.size(); ++i) {
        auto resultado = index.add(i, puntos[i].data());

        if (!resultado) {
            cerr << "Error al insertar ID " << i << "\n";
            return 1;
        }
    }

    // 3. Definir consulta y parametros.
    float consulta[] = {1.0f, 1.0f};

    size_t k = 3;
    auto resultado_hnsw = index.search(consulta, k);

    if (!resultado_hnsw)
        return 1;
    /*
    cout << "=== HNSW ORIGINAL ===\n";

    for (size_t i = 0; i < resultado_hnsw.size(); ++i) {
        cout << "ID: " << resultado_hnsw[i].member.key
            << " | Distancia: " << resultado_hnsw[i].distance
            << "\n";
    }

    // Ahora ejecutamos ABS.
    auto resultado_abs = index.search_abs(consulta, k, gamma);

    cout << "\n=== HNSW + ABS ===\n";
    for (size_t i = 0; i < resultado_abs.size(); ++i) {
        cout << "ID: " << resultado_abs[i].member.key
             << " | Distancia: " << resultado_abs[i].distance
             << "\n";
    }
    auto resultado = indice_vacio.search_abs(
        consulta,
        3,
        0.5
    );

    cout << "CP-08 Indice vacio"
        << " | Exito: " << (resultado ? "SI" : "NO")
        << " | Resultados: " << resultado.size()
        << "\n";
    */
    // CP-09: Busqueda despues de eliminar un vector

    auto eliminado = index.remove(1);

    if (!eliminado || eliminado.completed != 1) {
        cerr << "CP-09: Error al eliminar el vector\n";
        return 1;
    }
    cout << "\n=== CP-09: VECTOR ELIMINADO ===\n";

    cout << "Vectores eliminados: "
        << eliminado.completed << "\n";
    auto resultado_original = index.search(consulta, 3);

    bool original_correcto = static_cast<bool>(resultado_original) && resultado_original.size() == 3;

    for (size_t i = 0; i < resultado_original.size(); i++) {

        auto id = resultado_original[i].member.key;

        if (id == 1) {
            original_correcto = false;
        }
    }

    cout << "HNSW original sin ID eliminado: "
        << (original_correcto ? "SI" : "NO") << "\n";
    
    auto resultado_abs = index.search_abs(consulta, 3, 0.2);

    bool abs_correcto = static_cast<bool>(resultado_abs) && resultado_abs.size() == 3;

    for (size_t i = 0; i < resultado_abs.size(); i++) {

        auto id = resultado_abs[i].member.key;

        if (id == 1) {
            abs_correcto = false;
        }
    }

    cout << "ABS sin ID eliminado: "
        << (abs_correcto ? "SI" : "NO") << "\n";

    cout << "CP-09: "
        << (original_correcto && abs_correcto ? "APROBADO" : "FALLO")
        << "\n";
    // =======================================================
    // CP-10: ABS vs Rescue con presupuesto cero
    // =======================================================

    cout << "\n=== CP-10: RESCUE CON PRESUPUESTO CERO ===\n";

    const double gamma = 0.2;
    const size_t capacidad = 100;
    const size_t maximoNA = 0;

    auto abs_cp10 = index.search_abs(consulta, 3, gamma);

    if (!abs_cp10) {
        cerr << "Error al ejecutar ABS\n";
        return 1;
    }

    // Guardamos los resultados antes de realizar otra búsqueda.
    vector<size_t> ids_abs;
    vector<float> distancias_abs;

    for (size_t i = 0; i < abs_cp10.size(); i++) {
        ids_abs.push_back(abs_cp10[i].member.key);
        distancias_abs.push_back(abs_cp10[i].distance);
    }

    auto rescue_cp10 = index.search_abs_rescue(
        consulta, 3, gamma, capacidad, maximoNA
    );

    if (!rescue_cp10) {
        cerr << "Error al ejecutar Rescue CP-10\n";
        return 1;
    }

    bool cp10_correcto = ids_abs.size() == rescue_cp10.size();

    if (cp10_correcto) {
        for (size_t i = 0; i < rescue_cp10.size(); i++) {
            if (ids_abs[i] != rescue_cp10[i].member.key ||
                fabs(distancias_abs[i] - rescue_cp10[i].distance) > 1e-5f) {
                cp10_correcto = false;
                break;
            }
        }
    }

    cout << "Resultados ABS: " << ids_abs.size() << "\n";
    cout << "Resultados Rescue: " << rescue_cp10.size() << "\n";

    cout << "CP-10: "
        << (cp10_correcto ? "APROBADO" : "FALLO") << "\n";


    // =======================================================
    // CP-11: Rescue con propagación limitada
    // =======================================================

    cout << "\n=== CP-11: RESCUE ACTIVADO ===\n";
    auto rescue_cp11 = index.search_abs_rescue(consulta,3, 0.2, 100,30);
    if (!rescue_cp11) {
        cerr << "Error al ejecutar Rescue CP-11\n";
        return 1;
    }

    bool cp11_correcto = rescue_cp11.size() == 3;

    for (size_t i = 0; i < rescue_cp11.size(); i++) {

        auto id = rescue_cp11[i].member.key;

        if (id == 1) {
            cp11_correcto = false;
        }

        // Verificar que no existan IDs duplicados.
        for (size_t j = 0; j < i; j++) {
            if (id == rescue_cp11[j].member.key) {
                cp11_correcto = false;
            }
        }

        // Verificar orden ascendente por distancia.
        if (i > 0 &&
            rescue_cp11[i].distance < rescue_cp11[i - 1].distance) {
            cp11_correcto = false;
        }

        cout << "ID: " << id
            << " | Distancia: " << rescue_cp11[i].distance
            << "\n";
    }

    cout << "Expansiones totales: "
        << rescue_cp11.visited_members << "\n";

    cout << "Distancias calculadas: "
        << rescue_cp11.computed_distances << "\n";

    cout << "CP-11: "
        << (cp11_correcto ? "APROBADO" : "FALLO") << "\n";
    // ======================================================
    // CP-12: VALIDACION FUNCIONAL ABS + RESCUE
    // ======================================================

    cout << "\n=== CP-12: VALIDACION FUNCIONAL RESCUE ===\n";

    const size_t N = 10000;
    const size_t DIM = 32;
    const size_t K = 10;
    const size_t Q = 100;

    const double GAMMA = 0.05;
    const size_t CAPACIDAD = 100;
    const size_t PRESUPUESTO = 30;

    mt19937 generador(25);
    uniform_real_distribution<float> distribucion(0.0f, 100.0f);

    // Crear índice
    metric_punned_t metrica_cp12 =
        metric_punned_t::builtin(DIM, metric_kind_t::l2sq_k);

    index_dense_t indice_cp12 = index_dense_t::make(metrica_cp12);

    if (!indice_cp12.try_reserve(N)) {
        cerr << "CP-12: Error al reservar indice\n";
        return 1;
    }

    // Generar vectores
    vector<vector<float>> datos(N, vector<float>(DIM));

    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < DIM; j++) {
            datos[i][j] = distribucion(generador);
        }

        auto agregado = indice_cp12.add(i, datos[i].data());

        if (!agregado) {
            cerr << "CP-12: Error al insertar vector " << i << "\n";
            return 1;
        }
    }

    size_t pruebas_correctas = 0;
    size_t consultas_con_rescue = 0;
    size_t expansiones_adicionales = 0;
    size_t distancias_adicionales = 0;

    bool cp12_correcto = true;

    // Ejecutar 100 consultas
    for (size_t q = 0; q < Q; q++) {

        // Consultas reproducibles pertenecientes al índice
        size_t id_consulta = (q * 97) % N;
        float const* consulta_cp12 = datos[id_consulta].data();

        // -----------------------------------------
        // 1. ABS baseline
        // -----------------------------------------

        auto abs = indice_cp12.search_abs(
            consulta_cp12, K, GAMMA
        );

        if (!abs) {
            cp12_correcto = false;
            break;
        }

        // Copiar resultados porque USearch reutiliza buffers
        vector<pair<uint64_t, float>> resultados_abs;

        for (size_t i = 0; i < abs.size(); i++) {
            resultados_abs.push_back({
                static_cast<uint64_t>(abs[i].member.key),
                abs[i].distance
            });
        }

        size_t expansiones_abs = abs.visited_members;
        size_t distancias_abs = abs.computed_distances;

        // -----------------------------------------
        // 2. Rescue con presupuesto cero
        // -----------------------------------------

        auto rescue_cero = indice_cp12.search_abs_rescue(
            consulta_cp12, K, GAMMA, CAPACIDAD, 0
        );

        if (!rescue_cero ||
            rescue_cero.size() != resultados_abs.size()) {
            cp12_correcto = false;
            break;
        }

        for (size_t i = 0; i < rescue_cero.size(); i++) {

            if (rescue_cero[i].member.key != resultados_abs[i].first ||
                fabs(rescue_cero[i].distance -
                    resultados_abs[i].second) > 1e-4f) {

                cp12_correcto = false;
                break;
            }
        }

        if (!cp12_correcto)
            break;

        // -----------------------------------------
        // 3. Rescue activado
        // -----------------------------------------

        auto rescue = indice_cp12.search_abs_rescue(
            consulta_cp12,
            K,
            GAMMA,
            CAPACIDAD,
            PRESUPUESTO
        );

        if (!rescue || rescue.size() != K) {
            cp12_correcto = false;
            break;
        }

        // Comprobar orden e IDs duplicados
        for (size_t i = 0; i < rescue.size(); i++) {

            if (i > 0 &&
                rescue[i].distance < rescue[i - 1].distance) {
                cp12_correcto = false;
            }

            for (size_t j = 0; j < i; j++) {
                if (rescue[i].member.key == rescue[j].member.key) {
                    cp12_correcto = false;
                }
            }
        }

        if (!cp12_correcto)
            break;

        // -----------------------------------------
        // 4. Comprobar presupuesto
        // -----------------------------------------

        size_t expansiones_total = rescue.visited_members;
        size_t distancias_total = rescue.computed_distances;

        if (expansiones_total < expansiones_abs ||
            expansiones_total - expansiones_abs > PRESUPUESTO) {

            cp12_correcto = false;
            break;
        }

        if (distancias_total < distancias_abs) {
            cp12_correcto = false;
            break;
        }

        size_t adicionales = expansiones_total - expansiones_abs;

        if (adicionales > 0)
            consultas_con_rescue++;

        expansiones_adicionales += adicionales;
        distancias_adicionales += distancias_total - distancias_abs;

        pruebas_correctas++;
    }

    // -----------------------------------------
    // Resultados
    // -----------------------------------------

    cout << "Vectores: " << N << "\n";
    cout << "Consultas: " << Q << "\n";
    cout << "Consultas verificadas: " << pruebas_correctas << "\n";

    cout << "Consultas con expansiones Rescue: "
        << consultas_con_rescue << "\n";

    cout << "Expansiones adicionales totales: "
        << expansiones_adicionales << "\n";

    cout << "Distancias adicionales totales: "
        << distancias_adicionales << "\n";

    cout << "CP-12: "
        << (cp12_correcto && pruebas_correctas == Q
            ? "APROBADO" : "FALLO")
        << "\n";
    return original_correcto && abs_correcto && cp10_correcto && cp11_correcto && cp12_correcto && pruebas_correctas == Q ? 0 : 1;
}
