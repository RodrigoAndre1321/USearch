import h5py
import numpy as np
import time
from pathlib import Path
CARPETA = Path(r"D:\PROYECTOEDAD\ann_datasets")
origen = CARPETA / "glove-100-angular.hdf5"
destino = CARPETA / "glove100_bin"
destino.mkdir(parents=True, exist_ok=True)
N = 1183514
dimensiones = 100
Num_consultas = 50
K = 50
SEMILLA = 42
BLOQUE = 50000
inicio_total = time.perf_counter()
with h5py.File(origen, "r") as archivo:
    train = archivo["train"]
    print("Forma original:", train.shape)
    if train.shape != (N, dimensiones):
        raise ValueError("Dimensiones incorrectas")
    print("\nExportando GloVe-100...")
    with open(destino / "train.bin", "wb") as salida:
        for inicio in range(0, N, BLOQUE):
            fin = min(inicio + BLOQUE, N)
            datos = np.asarray(train[inicio:fin],dtype="<f4")
            if not np.all(np.isfinite(datos)):
                raise ValueError("Vectores no validos")
            normas = np.linalg.norm(datos,axis=1,keepdims=True)
            if np.any(normas == 0): raise ValueError("Vectores de norma cero")
            datos = datos / normas
            datos = np.ascontiguousarray(datos,dtype="<f4")
            datos.tofile(salida)
            print(f"Exportados: {fin}/{N}")
datos = np.memmap(destino / "train.bin", dtype="<f4",mode="r",shape=(N, dimensiones))
rng = np.random.default_rng(SEMILLA)
ids_consultas = rng.choice(N,size=Num_consultas,replace=False)
consultas = np.asarray(datos[ids_consultas],dtype=np.float32)
vecinos_exactos = np.empty((Num_consultas, K),dtype=np.int32)
print("\nCalculando ground truth GloVe-100...")
for i in range(Num_consultas):
    consulta = consultas[i]
    id_consulta = ids_consultas[i]
    distancias = np.empty(N, dtype=np.float64)
    for inicio in range(0, N, BLOQUE):
        fin = min(inicio + BLOQUE, N)
        diferencia = (datos[inicio:fin].astype(np.float64)- consulta)
        distancias[inicio:fin] = np.sum( diferencia * diferencia,axis=1)
    distancias[id_consulta] = np.inf
    mejores = np.argsort(distancias,kind="stable")[:K]
    vecinos_exactos[i] = mejores
    print(
        f"Consulta {i + 1}/{Num_consultas} "
        f"| ID={id_consulta} "
        f"| dK={distancias[mejores[-1]]:.6f}"
    )
assert len(np.unique(ids_consultas)) == Num_consultas
assert vecinos_exactos.shape == (Num_consultas, K)
assert np.all(vecinos_exactos >= 0)
assert np.all(vecinos_exactos < N)
for i in range(Num_consultas):
    assert ids_consultas[i] not in vecinos_exactos[i]
    assert len(np.unique(vecinos_exactos[i])) == K
consultas.astype("<f4").tofile( destino / "consultas.bin")
ids_consultas.astype("<i4").tofile(destino / "ids_consultas.bin")
vecinos_exactos.astype("<i4").tofile(destino / "vecinos_exactos.bin")
fin_total = time.perf_counter()
print("\n=== GloVe-100 PREPARADO ===")
print("Vectores:", N)
print("Dimensiones:", dimensiones)
print("Consultas:", consultas.shape)
print("Ground truth:", vecinos_exactos.shape)
print("Tiempo:", fin_total - inicio_total, "segundos")
print("Archivos guardados en:", destino)
