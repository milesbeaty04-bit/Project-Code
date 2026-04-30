  # %%
# Scientific Computing with Python
# Numerical Linear Algebra Demonstrations
# Miles Beaty Presentation

import numpy as np
#Imports NumPy, the main Python library for numerical computing.
# %%
print("\n==============================")
print("Demo 1: Solving Ax = b")
print("==============================")

A = np.array([[3., 1., -1.],
              [2., 4., 1.],
              [-1., 2., 5.]])
#Defines the coefficient matrix A.
#This represents the system:
#3x + y − z = 4
#2x + 4y + z = 1
#−x + 2y + 5z = 1

b = np.array([4., 1., 1.])
#This is the right-hand side vector b.

x = np.linalg.solve(A, b)
#Uses NumPy’s built-in linear system solver.
#This internally uses LU decomposition.

print("Solution x:")
print(x)
#Displays the computed solution vector.

residual = b - A @ x
#Computes the residual.
#The @ symbol means matrix multiplication.

print("\nResidual vector:")
print(residual)

print("\nResidual norm:")
print(np.linalg.norm(residual))
#Computes the magnitude of the residual vector.
#If near zero → good solution.

# %%
print("\n==============================")
print("Demo 2: Conditioning Example")
print("==============================")

# Well conditioned matrix
A1 = np.array([[1., 2.],
               [3., 4.]])

print("Condition number of A1:")
print(np.linalg.cond(A1))
#Computes the condition number of matrix A.
#Condition number measures sensitivity of the solution.
#Small → stable
#Large → unstable

# Nearly singular matrix
A2 = np.array([[1., 1.],
               [1., 1.00001]])
#This matrix is almost singular.
#Two rows are nearly identical.

print("\nCondition number of A2:")
print(np.linalg.cond(A2))

b = np.array([2., 2.])
x1 = np.linalg.solve(A2, b)
#Solves the system normally.

b_perturbed = np.array([2., 2.00001])
#Small change in b.
x2 = np.linalg.solve(A2, b_perturbed)
#Shows how a tiny change produces a big difference in the solution.
#This demonstrates ill conditioning.

print("\nOriginal solution:")
print(x1)

print("\nSolution after tiny change in b:")
print(x2)

# %%
print("\n==============================")
print("Demo 3: Gaussian Elimination (Custom Implementation)")
print("==============================")


def gaussian_elimination(A, b):
#Defines a custom algorithm to solve the system.
    A = A.astype(float)
#Ensures values are floating point numbers.
#Important for numerical computation.
    b = b.astype(float)
    n = len(b)
#Number of equations.

    # Forward elimination
    for k in range(n - 1):
#Selects the pivot row.
        for i in range(k + 1, n):
            factor = A[i, k] / A[k, k]
#Computes the elimination multiplier.
            A[i, k:] = A[i, k:] - factor * A[k, k:]
#Subtracts a multiple of the pivot row.
#This creates zeros below the pivot.
            b[i] = b[i] - factor * b[k]

    # Back substitution
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
#Starts solving from the bottom row upward.
        x[i] = (b[i] - np.dot(A[i, i + 1:], x[i + 1:])) / A[i, i]
#Solves each variable using known values.

    return x


A = np.array([[3., 1., -1.],
              [2., 4., 1.],
              [-1., 2., 5.]])

b = np.array([4., 1., 1.])

x_custom = gaussian_elimination(A.copy(), b.copy())

print("Custom Gaussian elimination solution:")
print(x_custom)

print("\nNumPy solution:")
print(np.linalg.solve(A, b))

# %%
print("\n==============================")
print("Demo 4: Jacobi Iterative Method")
print("==============================")


def jacobi(A, b, iterations=15):
#Defines an iterative solver.

    n = len(b)
    x = np.zeros(n)
#Initial guess.

    D = np.diag(A)
#Extracts the diagonal elements.
    R = A - np.diagflat(D)
#Creates matrix without the diagonal.

    for i in range(iterations):
        x = (b - R @ x) / D
#Jacobi iteration formula.
#Each iteration updates the solution estimate.
        residual = np.linalg.norm(b - A @ x)
#Measures error after each step.
        print("Iteration", i + 1, "Residual:", residual)

    return x


A = np.array([[4., -1., 0.],
              [-1., 4., -1.],
              [0., -1., 3.]])

b = np.array([15., 10., 10.])

x_jacobi = jacobi(A, b)

print("\nJacobi solution:")
print(x_jacobi)

print("\nNumPy solution:")
print(np.linalg.solve(A, b))

# %%
print("\n==============================")
print("Demo 5: Power Method (Eigenvalues)")
print("==============================")


def power_method(A, iterations=20):

    n = A.shape[0]
    x = np.ones(n)
#Initial vector.

    for i in range(iterations):
        x = A @ x
#Multiply by matrix.
#This pushes the vector toward the dominant eigenvector.
        x = x / np.linalg.norm(x)
#Normalize vector so it doesn’t grow infinitely.

    eigenvalue = x @ A @ x
#Rayleigh quotient estimate of the eigenvalue.

    return eigenvalue, x


A = np.array([[2., 1.],
              [1., 3.]])

eigval, eigvec = power_method(A)

print("Dominant eigenvalue (Power Method):")
print(eigval)

print("\nAssociated eigenvector:")
print(eigvec)

print("\nNumPy eigenvalues:")
print(np.linalg.eigvals(A))