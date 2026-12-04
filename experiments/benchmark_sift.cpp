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
constexpr size_t HILOS = 4;
constexpr size_t REPETICIONES = 5;
constexpr size_t N = 1000000;
constexpr size_t Q = 50;
constexpr size_t DIM = 128;
constexpr size_t K = 50;
constexpr size_t BLOQUE = 10000;
using Clock = chrono::steady_clock;
const string CARPETA = R"(D:\PROYECTOEDAD\ann_datasets\sift1m_bin)";
const string CARPETA_GT = CARPETA;
struct Resultado {
    double recall = 0.0;
    double latencia = 0.0;
    double distancias = 0.0;
    double expansiones = 0.0;
};
template <typename T>
bool leerBinario(const string& ruta,vector<T>& datos,size_t cantidad) {
    ifstream archivo(ruta, ios::binary | ios::ate);
    if (!archivo) {
        cerr << "No se pudo abrir: " << ruta << "\n";
        return false;
    }
    streamsize bytes = static_cast<streamsize>(cantidad * sizeof(T));
    if (archivo.tellg() != bytes) {
        cerr << "Tamano incorrecto: " << ruta << "\n";
        return false;
    }
    archivo.seekg(0);
    datos.resize(cantidad);
    archivo.read(reinterpret_cast<char*>(datos.data()),bytes);
    return static_cast<bool>(archivo);
}
bool construirIndice(index_dense_t& index) {
    ifstream archivo(CARPETA + "\\train.bin",ios::binary);
    if (!archivo) {
        cerr << "No se pudo abrir train.bin\n";
        return false;
    }
    vector<float> bloque(BLOQUE * DIM);
    size_t insertados = 0;
    while (insertados < N) {
        size_t leer = min(BLOQUE,N - insertados);
        streamsize bytes = static_cast<streamsize>(leer * DIM * sizeof(float));
        archivo.read(reinterpret_cast<char*>(bloque.data()), bytes);
        if (!archivo) {
            cerr << "Error leyendo train.bin\n";
            return false;
        }
        atomic<bool> errorInsercion{false};
        atomic<size_t> idError{0};
        vector<thread> trabajadores;
        trabajadores.reserve(HILOS);
        for (size_t hilo = 0; hilo < HILOS; hilo++) {
            trabajadores.emplace_back([&, hilo]() {
                size_t comienzo =(leer * hilo) / HILOS;
                size_t final =(leer * (hilo + 1)) / HILOS;
                for (size_t j = comienzo; j < final; j++) {
                    if (errorInsercion.load()) break;
                    const float* punto =bloque.data() + j * DIM;
                    size_t id = insertados + j;
                    auto resultado = index.add( id,punto,hilo);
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
        if (insertados % 100000 == 0 || insertados == N) {
            cout << "Insertados: "<< insertados << "/" << N << endl;
        }
    }

    return true;
}
double calcularRecall(const vector<size_t>& aproximados,const int32_t* exactos) {
    size_t aciertos = 0;
    for (size_t j = 0; j < K; j++) {
        size_t id = static_cast<size_t>(exactos[j]);
        if (find(aproximados.begin(),aproximados.end(),id) != aproximados.end()) {
            aciertos++;
        }
    }
    return static_cast<double>(aciertos) / K;
}
Resultado evaluar(index_dense_t& index,const vector<float>& consultas,const vector<int32_t>& idsConsultas,const vector<int32_t>& vecinosExactos,const string& algoritmo,
    size_t expansion,double gamma,size_t capacidad,size_t presupuesto) {
    if (algoritmo == "HNSW") {
        index.change_expansion_search(expansion);
    }
    else {
        index.change_expansion_search(K + 1);
    }
    Resultado estadisticas;
    auto buscar = [&](const float* consulta) {
        if (algoritmo == "HNSW") {
            return index.search(
                consulta, K + 1
            );
        }
        if (algoritmo == "ABS") {
            return index.search_abs(
                consulta, K + 1, gamma
            );
        }
        return index.search_abs_rescue(
            consulta,
            K + 1,
            gamma,
            capacidad,
            presupuesto
        );
    };
    for (size_t i = 0; i < Q; i++) {
        auto resultado = buscar(consultas.data() + i * DIM);
        if (!resultado) {
            throw runtime_error(
                "Error durante el calentamiento"
            );
        }
    }
    for (size_t repeticion = 0;repeticion < REPETICIONES; repeticion++) {
        for (size_t i = 0; i < Q; i++) {
            const float* consulta =consultas.data() + i * DIM;
            auto inicio = Clock::now();
            auto resultado = buscar(consulta);
            auto fin = Clock::now();
            if (!resultado) {
                throw runtime_error(
                    "Busqueda fallida: " +
                    algoritmo +
                    " consulta=" +
                    to_string(i)
                );
            }
            estadisticas.latencia +=chrono::duration<double, micro>(fin - inicio).count();
            estadisticas.distancias +=resultado.computed_distances;
            estadisticas.expansiones += resultado.visited_members;
            vector<size_t> aproximados;
            aproximados.reserve(K);

            for (size_t j = 0; j < resultado.size(); j++) {

                size_t id = static_cast<size_t>(
                    resultado[j].member.key
                );
                if (id >= N) {
                    throw runtime_error(
                        "ID fuera de rango"
                    );
                }
                if (id == static_cast<size_t>(idsConsultas[i]))
                    continue;
                if (find(aproximados.begin(),aproximados.end(),id) != aproximados.end()) {
                    throw runtime_error(
                        "ID duplicado"
                    );
                }
                aproximados.push_back(id);
                if (aproximados.size() == K)
                    break;
            }
            if (aproximados.size() != K) {
                throw runtime_error(
                    "Cantidad insuficiente de resultados"
                );
            }

            const int32_t* exactos =
                vecinosExactos.data() + i * K;

            estadisticas.recall += calcularRecall(
                aproximados,
                exactos
            );
        }
    }
    const size_t total = Q * REPETICIONES;
    estadisticas.recall /= total;
    estadisticas.latencia /= total;
    estadisticas.distancias /= total;
    estadisticas.expansiones /= total;

    return estadisticas;
}
void imprimirResultado(ostream& salida,const string& algoritmo,size_t expansion,double gamma,size_t capacidad,size_t presupuesto, double tiempoIndexado,const Resultado& r) {

    salida << fixed << setprecision(6);
    salida << algoritmo << "," << N << "," << DIM << "," << Q << "," << REPETICIONES << "," << K << ",";
    if (algoritmo == "HNSW")
        salida << expansion << ",";
    else
        salida << "NA,";

    if (algoritmo == "HNSW")
        salida << "NA,";
    else
        salida << gamma << ",";

    if (algoritmo == "RESCUE") {
        salida << capacidad << ","
               << presupuesto << ",";
    }
    else {
        salida << "NA,NA,";
    }
    salida << r.recall << "," << tiempoIndexado << "," << r.latencia << ","
           << r.distancias << ","
           << r.expansiones << std::endl;
}
int main() {
    try {
        std::cout << "=== SIFT1M + ABS + RESCUE ==="<<std::endl;
        std::cout << "Vectores: " << N <<std::endl;
        std::cout << "Dimensiones: " << DIM <<std::endl;
        std::cout << "Consultas: " << Q <<std::endl;
        std::cout << "K: " << K <<std::endl;
        std::cout << "Hilos de indexado: " << HILOS <<std::endl;
        vector<float> consultas;
        vector<int32_t> idsConsultas;
        vector<int32_t> vecinosExactos;
        if (!leerBinario(CARPETA_GT + "\\consultas.bin",consultas, Q * DIM) ||
            !leerBinario(CARPETA_GT + "\\ids_consultas.bin",idsConsultas, Q) ||
            !leerBinario(CARPETA_GT + "\\vecinos_exactos.bin",vecinosExactos,Q * K)) {
            cerr << "Error cargando ground truth\n";
            return 1;
        }
        for (size_t i = 0; i < Q; i++) {
            if (idsConsultas[i] < 0 || idsConsultas[i] >= static_cast<int32_t>(N)) {
                throw runtime_error(
                    "ID de consulta invalido"
                );
            }
            for (size_t j = 0; j < K; j++) {
                int32_t id = vecinosExactos[i * K + j];
                if (id < 0 ||
                    id >= static_cast<int32_t>(N) ||
                    id == idsConsultas[i]) {
                    throw runtime_error(
                        "Ground truth invalido"
                    );
                }
            }
        }
        metric_punned_t metric(DIM, metric_kind_t::l2sq_k,scalar_kind_t::f32_k);
        auto inicioIndexado = Clock::now();
        index_dense_t index = index_dense_t::make(metric);
        if (!index.try_reserve(
            index_limits_t(N, HILOS)
        )) {
            cerr << "Error reservando memoria\n";
            return 1;
        }
        std::cout << "\nConstruyendo indice...\n";
        if (!construirIndice(index))
            return 1;
        auto finIndexado = Clock::now();
        double tiempoIndexado =chrono::duration<double>(finIndexado - inicioIndexado).count();
        std::cout << "Indice construido: " << index.size() << "\n";
        std::cout << "Tiempo de indexado: " << tiempoIndexado << " segundos\n";
        if (index.size() != N) {
            cerr << "Tamano incorrecto del indice\n";
            return 1;
        }
        size_t presentes = 0;
        for (size_t i = 0; i < N; i++) {
            if (index.contains(i))
                presentes++;
        }
        std::cout << "IDs presentes: "<< presentes << "/" << N << "\n";
        if (presentes != N) return 1;
        const vector<size_t> expansiones = {
            51, 100, 200, 400, 800, 1600, 3200, 6400
        };
        const vector<double> gammasABS = {
            0.0, 0.025, 0.05, 0.075,
            0.10, 0.125, 0.15, 0.20
        };
        const vector<double> gammasRescue = {
            0.025, 0.05, 0.075, 0.10, 0.125
        };
        const vector<size_t> capacidades = {
            100
        };
        const vector<size_t> presupuestos = {
            0, 10, 30, 50, 100, 200, 400
        };
        ofstream csv("experimento_B_sift.csv");
        if (!csv) {
            cerr << "Error creando CSV\n";
            return 1;
        }
        string encabezado =
            "Algoritmo,N,DIM,Q,Repeticiones,K,Expansion,Gamma,"
            "Capacidad,Presupuesto,Recall,Indexado_s,"
            "Latencia_us,Distancias,Expansiones";

        std::cout << std::endl << encabezado << std::endl;
        csv << encabezado << "\n";
        auto ejecutar = [&](
            const string& algoritmo,
            size_t expansion,
            double gamma,
            size_t capacidad,
            size_t presupuesto
        ) {
            Resultado r = evaluar(index,consultas,idsConsultas,vecinosExactos,algoritmo,expansion,gamma,capacidad,presupuesto);
            imprimirResultado(std::cout,algoritmo,expansion,gamma,capacidad,presupuesto,tiempoIndexado,r);
            imprimirResultado(csv,algoritmo,expansion,gamma,capacidad,presupuesto,tiempoIndexado,r);
            csv.flush();
            std::cout.flush();
        };
        for (size_t expansion : expansiones) {
            ejecutar("HNSW",expansion,0.0,0,0);
        }
        for (double gamma : gammasABS) {
            ejecutar("ABS",0,gamma,0, 0);
        }
        for (double gamma : gammasRescue) {
            for (size_t capacidad : capacidades) {
                for (size_t presupuesto : presupuestos) {
                    ejecutar("RESCUE",0,gamma, capacidad,presupuesto);
                }
            }
        }
        csv.close();
        std::cout << std::endl<<"Benchmark terminado correctamente."<<std::endl;
        std::cout << "CSV: experimento_B_sift.csv"<<std::endl;
        return 0;

    }
    catch (const exception& e) {
        cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
