import numpy as np

print("====================================")
print(" T5: PROPIEDADES DE LOS DETERINANTES ")
print("====================================\n")

# =====================================================
# 🔹 FUNCIÓN PARA MOSTRAR MATRIZ Y DETERMINANTE
# =====================================================
def mostrar_det(M, nombre="M"):
    print(f"Matriz {nombre}:")
    print(M)
    det = np.linalg.det(M)
    print(f"det({nombre}) = {det}\n")
    return det


# =====================================================
# 🔹 1. det(I) = 1
# =====================================================
print("=== PROPIEDAD 1: det(I) = 1 ===\n")

I3 = np.identity(3)
print("Ejercicio 1:")
mostrar_det(I3, "I3")

I4 = np.identity(4)
print("Ejercicio 2:")
mostrar_det(I4, "I4")


# =====================================================
# 🔹 2. Intercambiar filas cambia el signo
# =====================================================
print("=== PROPIEDAD 2: Intercambio de filas cambia el signo ===\n")

A = np.array([[1,2,3],[4,5,6],[7,8,10]])
print("Ejercicio 1:")
detA = mostrar_det(A, "A")

B = A.copy()
B[[0,1]] = B[[1,0]]
print("Intercambiamos F1 y F2")
detB = mostrar_det(B, "B")

print("Verificación: det(B) = -det(A)\n")

# Ejercicio 2
C = np.array([[2,1,0],[3,4,5],[1,2,3]])
print("Ejercicio 2:")
detC = mostrar_det(C, "C")

D = C.copy()
D[[1,2]] = D[[2,1]]
print("Intercambiamos F2 y F3")
detD = mostrar_det(D, "D")

print("Verificación: det(D) = -det(C)\n")


# =====================================================
# 🔹 3. Multiplicar una fila por k multiplica el determinante
# =====================================================
print("=== PROPIEDAD 3: Multiplicar fila por escalar ===\n")

E = np.array([[1,2,3],[4,5,6],[7,8,9]])
print("Ejercicio 1:")
detE = mostrar_det(E, "E")

E2 = E.copy()
E2[0] *= 3
print("Multiplicamos F1 por 3")
detE2 = mostrar_det(E2, "E2")

print("Verificación: det(E2) = 3 * det(E)\n")

# Ejercicio 2
F = np.array([[2,0,1],[1,3,2],[4,1,5]])
print("Ejercicio 2:")
detF = mostrar_det(F, "F")

F2 = F.copy()
F2[2] *= -2
print("Multiplicamos F3 por -2")
detF2 = mostrar_det(F2, "F2")

print("Verificación: det(F2) = -2 * det(F)\n")


# =====================================================
# 🔹 4. Sumar múltiplo de fila no cambia determinante
# =====================================================
print("=== PROPIEDAD 4: Sumar múltiplo de una fila ===\n")

G = np.array([[1,2,3],[4,5,6],[7,8,10]])
print("Ejercicio 1:")
detG = mostrar_det(G, "G")

G2 = G.copy()
G2[1] = G2[1] + 2*G2[0]
print("F2 = F2 + 2*F1")
detG2 = mostrar_det(G2, "G2")

print("Verificación: det(G2) = det(G)\n")

# Ejercicio 2
H = np.array([[2,1,0],[3,4,5],[1,2,3]])
print("Ejercicio 2:")
detH = mostrar_det(H, "H")

H2 = H.copy()
H2[2] = H2[2] - H2[0]
print("F3 = F3 - F1")
detH2 = mostrar_det(H2, "H2")

print("Verificación: det(H2) = det(H)\n")


# =====================================================
# 🔹 5. Matriz triangular → producto de la diagonal
# =====================================================
print("=== PROPIEDAD 5: Matriz triangular ===\n")

T1 = np.array([[2,1,3],[0,5,2],[0,0,4]])
print("Ejercicio 1:")
detT1 = mostrar_det(T1, "T1")
print("Producto diagonal:", 2*5*4, "\n")

T2 = np.array([[3,2,1],[0,4,5],[0,0,6]])
print("Ejercicio 2:")
detT2 = mostrar_det(T2, "T2")
print("Producto diagonal:", 3*4*6, "\n")


# =====================================================
# 🔹 6. Fila de ceros → determinante = 0
# =====================================================
print("=== PROPIEDAD 6: Fila nula ===\n")

N1 = np.array([[1,2,3],[0,0,0],[4,5,6]])
print("Ejercicio 1:")
mostrar_det(N1, "N1")

N2 = np.array([[0,0,0],[2,3,1],[1,4,5]])
print("Ejercicio 2:")
mostrar_det(N2, "N2")


# =====================================================
# 🔹 7. Filas iguales → determinante = 0
# =====================================================
print("=== PROPIEDAD 7: Filas iguales ===\n")

R1 = np.array([[1,2,3],[1,2,3],[4,5,6]])
print("Ejercicio 1:")
mostrar_det(R1, "R1")

R2 = np.array([[2,1,0],[3,4,5],[3,4,5]])
print("Ejercicio 2:")
mostrar_det(R2, "R2")


# =====================================================
# 🔹 8. det(A^T) = det(A)
# =====================================================
print("=== PROPIEDAD 8: Transpuesta ===\n")

M1 = np.array([[2,3,1],[0,5,2],[7,8,9]])
print("Ejercicio 1:")
detM1 = mostrar_det(M1, "M1")

MT1 = M1.T
detMT1 = mostrar_det(MT1, "M1^T")

print("Verificación: iguales\n")

# Ejercicio 2
M2 = np.array([[1,4,2],[3,0,5],[6,1,2]])
print("Ejercicio 2:")
detM2 = mostrar_det(M2, "M2")

MT2 = M2.T
detMT2 = mostrar_det(MT2, "M2^T")

print("Verificación: iguales\n")


# =====================================================
# 🔹 9. det(kA) = k^n * det(A)
# =====================================================
print("=== PROPIEDAD 9: Escalar por matriz ===\n")

P = np.array([[1,2,1],[3,0,2],[1,4,0]])
k = 2
print("Ejercicio 1:")
detP = mostrar_det(P, "P")

detkP = mostrar_det(k*P, "kP")
print("Verificación:", (k**3)*detP, "\n")

# Ejercicio 2
Q = np.array([[2,1,3],[1,0,2],[4,5,6]])
k2 = -1
print("Ejercicio 2:")
detQ = mostrar_det(Q, "Q")

detkQ = mostrar_det(k2*Q, "kQ")
print("Verificación:", (k2**3)*detQ, "\n")
