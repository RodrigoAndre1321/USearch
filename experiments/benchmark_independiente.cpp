#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <atomic>
#include <usearch/index.hpp>
#include <usearch/index_dense.hpp>
using namespace std;
using namespace unum::usearch;
#ifndef IMPLEMENTACION
#define IMPLEMENTACION 2
#endif
constexpr size_t HILOS = 4;
constexpr size_t Q = 50;
constexpr size_t K = 50;
constexpr size_t BLOQUE = 10000;
constexpr size_t REPETICIONES = 5;
constexpr size_t CAPACIDAD = 100;
using Clock = chrono::steady_clock;
const string CARPETA = R"(D:\PROYECTOEDAD\ann_datasets)";
struct Dataset {
    string nombre;
    string ruta;
    size_t N;
    size_t DIM;
};

struct Configuracion {
    size_t expansion;
    double gamma;
    size_t presupuesto;
};

struct Resultado {
    double recall = 0.0;
    double latencia = 0.0;
    double distancias = 0.0;
    double expansiones = 0.0;
};

string nombreAlgoritmo() {

#if IMPLEMENTACION == 0
    return "HNSW";
#elif IMPLEMENTACION == 1
    return "ABS";
#elif IMPLEMENTACION == 2
    return "RESCUE";
#else
    #error Implementacion no valida
#endif

}
vector<Configuracion> obtenerConfiguraciones() {
#if IMPLEMENTACION == 0
    return {
        {51, 0.0, 0},
        {200, 0.0, 0},
        {800, 0.0, 0},
        {3200, 0.0, 0},
        {6400, 0.0, 0}
    };
#elif IMPLEMENTACION == 1
    return {
        {0, 0.025, 0},
        {0, 0.050, 0},
        {0, 0.075, 0},
        {0, 0.100, 0},
        {0, 0.125, 0},
        {0, 0.200, 0}
    };
#elif IMPLEMENTACION == 2
    return {
        {0, 0.025, 100},
        {0, 0.025, 400},
        {0, 0.050, 400},
        {0, 0.075, 200},
        {0, 0.100, 400},
        {0, 0.125, 400}
    };
#endif
}
template <typename T>
bool leerBinario(const string& ruta,vector<T>& datos,size_t cantidad) {
    ifstream archivo(ruta, ios::binary | ios::ate);
    if (!archivo)
        return false;
    streamsize bytes = static_cast<streamsize>(cantidad * sizeof(T));
    if (archivo.tellg() != bytes) return false;
    archivo.seekg(0);
    datos.resize(cantidad);
    archivo.read(reinterpret_cast<char*>(datos.data()),bytes);
    return static_cast<bool>(archivo);
}
bool construirIndice(index_dense_t& index,const Dataset& dataset) {
    ifstream archivo(
        dataset.ruta + "\\train.bin",
        ios::binary | ios::ate
    );
    if (!archivo)
        return false;
    streamsize bytesTotales = static_cast<streamsize>(dataset.N * dataset.DIM * sizeof(float));
    if (archivo.tellg() != bytesTotales) {
        cerr << "Tamano incorrecto de train.bin\n";
        return false;
    }
    archivo.seekg(0);
    vector<float> bloque(BLOQUE * dataset.DIM);
    size_t insertados = 0;
    while (insertados < dataset.N) {
        size_t leer = min(BLOQUE,dataset.N - insertados);
        streamsize bytes = static_cast<streamsize>(leer * dataset.DIM * sizeof(float));
        archivo.read(reinterpret_cast<char*>(bloque.data()),bytes);
        if (!archivo)
            return false;
        atomic<bool> errorInsercion{false};
        atomic<size_t> idError{0};
        vector<thread> trabajadores;
        trabajadores.reserve(HILOS);
        for (size_t hilo = 0; hilo < HILOS; hilo++) {
            trabajadores.emplace_back([&, hilo]() {
                size_t comienzo = (leer * hilo) / HILOS;
                size_t final = (leer * (hilo + 1)) / HILOS;
                for (size_t j = comienzo; j < final; j++) {
                    if (errorInsercion.load()) break;
                    const float* punto = bloque.data() + j * dataset.DIM;
                    size_t id = insertados + j;
                    auto resultado = index.add( id, punto, hilo);
                    if (!resultado) {
                        idError.store(id);
                        errorInsercion.store(true);
                        break;
                    }
                }
            });
        }
        for (auto& trabajador : trabajadores) {
            trabajador.join();
        }
        if (errorInsercion.load()) {
            cerr << "Error insertando ID " << idError.load() << "\n";
            return false;
        }
        insertados += leer;
        if (insertados % 100000 == 0 ||insertados == dataset.N) {
            cout << "Insertados: "<< insertados << "/"<< dataset.N << endl;
        }
    }
    return true;
}

double calcularRecall(
    const vector<size_t>& aproximados,
    const int32_t* exactos
) {
    size_t aciertos = 0;
    for (size_t j = 0; j < K; j++) {
        size_t id = static_cast<size_t>(exactos[j]);
        if (find(aproximados.begin(),aproximados.end(),id) != aproximados.end()) {
            aciertos++;
        }
    }
    return static_cast<double>(aciertos) / K;
}
Resultado evaluar(
    index_dense_t& index,
    const Dataset& dataset,
    const vector<float>& consultas,
    const vector<int32_t>& idsConsultas,
    const vector<int32_t>& vecinosExactos,
    const Configuracion& config
) {
#if IMPLEMENTACION == 0
    index.change_expansion_search(config.expansion);
#else
    index.change_expansion_search(K + 1);
#endif
    auto buscar = [&](const float* consulta) {
#if IMPLEMENTACION == 0
        return index.search(
            consulta, K + 1
        );

#elif IMPLEMENTACION == 1

        return index.search_abs(
            consulta, K + 1, config.gamma
        );

#elif IMPLEMENTACION == 2
        return index.search_abs_rescue(
            consulta,
            K + 1,
            config.gamma,
            CAPACIDAD,
            config.presupuesto
        );

#endif
    };
    Resultado estadisticas;
    for (size_t i = 0; i < Q; i++) {
        auto resultado = buscar(consultas.data() + i * dataset.DIM);
        if (!resultado)
            throw runtime_error("Error en calentamiento");
    }
    for (size_t repeticion = 0;repeticion < REPETICIONES;repeticion++) {
        for (size_t i = 0; i < Q; i++) {
            const float* consulta = consultas.data() + i * dataset.DIM;
            auto inicio = Clock::now();
            auto resultado = buscar(consulta);
            auto fin = Clock::now();
            if (!resultado) throw runtime_error("Error en busqueda");
            estadisticas.latencia += chrono::duration<double, micro>(fin - inicio).count();
            estadisticas.distancias += resultado.computed_distances;
            estadisticas.expansiones +=resultado.visited_members;
            vector<size_t> aproximados;
            aproximados.reserve(K);
            for (size_t j = 0; j < resultado.size(); j++) {
                size_t id = static_cast<size_t>(
                    resultado[j].member.key
                );
                if (id >= dataset.N)
                    throw runtime_error("ID fuera de rango");

                if (id == static_cast<size_t>(idsConsultas[i]))
                    continue;

                if (find(aproximados.begin(),aproximados.end(),id) != aproximados.end()) {

                    throw runtime_error("ID duplicado");
                }
                aproximados.push_back(id);
                if (aproximados.size() == K)break;
            }
            if (aproximados.size() != K) {
                throw runtime_error(
                    "Cantidad insuficiente de vecinos"
                );
            }
            estadisticas.recall += calcularRecall(aproximados,vecinosExactos.data() + i * K
            );
        }
    }
    size_t total = Q * REPETICIONES;
    estadisticas.recall /= total;
    estadisticas.latencia /= total;
    estadisticas.distancias /= total;
    estadisticas.expansiones /= total;

    return estadisticas;
}

void imprimirResultado( ostream& salida,const Dataset& dataset,size_t ejecucion, const Configuracion& config,double tiempoIndexado,const Resultado& resultado) {
    salida << fixed << setprecision(6);
    salida << dataset.nombre << "," << nombreAlgoritmo() << ","<< ejecucion << ","<< dataset.N << ","
           << dataset.DIM << ","<< Q << ","<< REPETICIONES << ","<< K << ",";
#if IMPLEMENTACION == 0

    salida << config.expansion << ","
           << "NA,NA,NA,";

#elif IMPLEMENTACION == 1

    salida << "NA,"
           << config.gamma << ","
           << "NA,NA,";

#elif IMPLEMENTACION == 2

    salida << "NA,"
           << config.gamma << ","
           << CAPACIDAD << ","
           << config.presupuesto << ",";

#endif

    salida << resultado.recall << ","
           << tiempoIndexado << ","
           << resultado.latencia << ","
           << resultado.distancias << ","
           << resultado.expansiones << "\n";
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) {
            cerr << "Uso: benchmark_independiente.exe "<< "sift|glove numero_ejecucion\n";
            return 1;
        }
        string opcion = argv[1];
        size_t ejecucion = stoull(argv[2]);
        if (ejecucion == 0) throw runtime_error("Ejecucion no valida");
        Dataset dataset;
        if (opcion == "sift") {
            dataset = {"SIFT1M",CARPETA + "\\sift1m_bin",1000000,128};
        }
        else if (opcion == "glove") {
            dataset = {"GloVe100", CARPETA + "\\glove100_bin", 1183514,100};
        }
        else {
            throw runtime_error("Dataset no valido");
        }
        cout << "=== EXPERIMENTO A ==="<<endl;
        cout << "Dataset: " << dataset.nombre << endl;
        cout << "Algoritmo: " << nombreAlgoritmo() << endl;
        cout << "Ejecucion: " << ejecucion << endl;
        cout << "Vectores: " << dataset.N << endl;
        cout << "Dimensiones: " << dataset.DIM << endl;
        cout << "Consultas: " << Q << endl;
        cout << "K: " << K << endl;
        cout << "Repeticiones: " << REPETICIONES << endl;
        vector<float> consultas;
        vector<int32_t> idsConsultas;
        vector<int32_t> vecinosExactos;
        if (!leerBinario(dataset.ruta + "\\consultas.bin", consultas, Q * dataset.DIM) ||
            !leerBinario( dataset.ruta + "\\ids_consultas.bin",idsConsultas, Q ) ||
            !leerBinario( dataset.ruta + "\\vecinos_exactos.bin",vecinosExactos, Q * K)) {
            throw runtime_error("Error leyendo ground truth");
        }
        vector<int32_t> idsOrdenados = idsConsultas;
        sort(idsOrdenados.begin(), idsOrdenados.end());
        if (adjacent_find(idsOrdenados.begin(),idsOrdenados.end()) != idsOrdenados.end()) {
            throw runtime_error("Consultas repetidas");
        }
        for (size_t i = 0; i < Q; i++) {
            if (idsConsultas[i] < 0 ||
                idsConsultas[i] >= static_cast<int32_t>(dataset.N)) {
                throw runtime_error("ID de consulta invalido");
            }
            for (size_t j = 0; j < K; j++) {
                int32_t id = vecinosExactos[i * K + j];
                if (id < 0 ||id >= static_cast<int32_t>(dataset.N) || id == idsConsultas[i]) {
                    throw runtime_error("Ground truth invalido");
                }
            }
        }

        metric_punned_t metric( dataset.DIM,metric_kind_t::l2sq_k,scalar_kind_t::f32_k);
        auto inicioIndexado = Clock::now();
        index_dense_t index = index_dense_t::make(metric);
        if (!index.try_reserve(
            index_limits_t(dataset.N, HILOS)
        )) {
            throw runtime_error("Error reservando memoria");
        }
        cout <<endl<<"Construyendo indice..."<<endl;
        if (!construirIndice(index, dataset))throw runtime_error("Error construyendo indice");
        auto finIndexado = Clock::now();
        double tiempoIndexado =chrono::duration<double>(finIndexado - inicioIndexado).count();
        if (index.size() != dataset.N) throw runtime_error("Tamano incorrecto del indice");
        size_t presentes = 0;
        for (size_t i = 0; i < dataset.N; i++) {
            if (index.contains(i)) presentes++;
        }
        if (presentes != dataset.N)
            throw runtime_error("Faltan IDs");
        cout << "IDs presentes: " << presentes << "/" << dataset.N << "\n";
        cout << "Tiempo de indexado: " << tiempoIndexado << " segundos\n";
        string nombreCSV = "A_" + opcion + "_" +nombreAlgoritmo() + "_" +to_string(ejecucion) + ".csv";
        ofstream csv(nombreCSV);
        if (!csv) throw runtime_error("Error creando CSV");
        string encabezado =
            "Dataset,Algoritmo,Ejecucion,N,DIM,Q,"
            "Repeticiones,K,Expansion,Gamma,Capacidad,"
            "Presupuesto,Recall,Indexado_s,Latencia_us,"
            "Distancias,Expansiones";
        cout << endl << encabezado << endl;
        csv << encabezado << endl;
        for (const Configuracion& config :
            obtenerConfiguraciones()) {
            Resultado resultado = evaluar(index,dataset,consultas,idsConsultas,vecinosExactos,config);
            imprimirResultado(cout, dataset, ejecucion,config, tiempoIndexado, resultado);
            imprimirResultado(csv, dataset, ejecucion,config, tiempoIndexado, resultado
            );
            csv.flush();
            cout.flush();
        }
        cout << "\nBenchmark terminado correctamente.\n";
        cout << "CSV: " << nombreCSV << "\n";
        return 0;
    }
    catch (const exception& e) {
        cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
