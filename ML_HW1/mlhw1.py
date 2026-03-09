import numpy as np
import matplotlib.pyplot as plt
import argparse

# 多項式 特徵轉換
def polynomial_basis(x, degree):
    return [[xi ** i for i in range(degree)] for xi in x]

# 零矩陣
def build_zero_matrix(n, m):
    return [[0] * m for _ in range(n)]

# 矩陣轉置
def transpose(A):
    rows, cols = len(A), len(A[0])
    result = build_zero_matrix(cols, rows)
    for i in range(rows):
        for j in range(cols):
            result[j][i] = A[i][j]
    return result

# 矩陣乘法
def matrix_multiplication(A, B):
    assert len(A[0]) == len(B), "矩陣維度不匹配，無法相乘"
    rowA, colA = len(A), len(A[0])
    _, colB = len(B), len(B[0])
    output = [[sum(A[i][k] * B[k][j] for k in range(colA)) for j in range(colB)] for i in range(rowA)]
    return output

# 單位矩陣
def identity_matrix(n):
    I = build_zero_matrix(n, n)
    for i in range(n):
        I[i][i] = 1
    return I

# 矩陣相加
def add_matrix(A, B):
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]

# LU分解
def LU_decomposition(A):
    n = len(A)
    L = identity_matrix(n)
    U = build_zero_matrix(n, n)
    for i in range(n):
        for j in range(i, n):
            U[i][j] = A[i][j] - sum(L[i][k] * U[k][j] for k in range(i))
        for j in range(i + 1, n):
            L[j][i] = (A[j][i] - sum(L[j][k] * U[k][i] for k in range(i))) / U[i][i]
    return L, U

# LU分解前項代替法
def forward_substitution(L, b):
    y = [0] * len(L)
    for i in range(len(L)):
        y[i] = (b[i] - sum(L[i][j] * y[j] for j in range(i))) / L[i][i]
    return y

# LU分解回代求解
def backward_substitution(U, y):
    x = [0] * len(U)
    for i in range(len(U) - 1, -1, -1):
        x[i] = (y[i] - sum(U[i][j] * x[j] for j in range(i + 1, len(U)))) / U[i][i]
    return x

# LU分解求Ax = b
def LU_solve_A_invert(A, b):
    L, U = LU_decomposition(A)
    y = forward_substitution(L, [row[0] for row in b])
    x = backward_substitution(U, y)
    return [[xi] for xi in x]

def inverse_matrix_LU(A):
    n = len(A)
    L, U = LU_decomposition(A)  # 取得 L 和 U
    I = identity_matrix(n)  # 單位矩陣
    A_inv = build_zero_matrix(n, n)  # 初始化逆矩陣

    # 逐列求解 X = A^{-1}
    for i in range(n):
        # LY = I[:, i] (求解 Y)
        Y = forward_substitution(L, [I[j][i] for j in range(n)])
        # UX = Y (求解 X)
        X = backward_substitution(U, Y)
        # 將解出的 X 存入逆矩陣的對應列
        for j in range(n):
            A_inv[j][i] = X[j]
    
    return A_inv

def hessian_matrix(A, lambd):
    A_T = transpose(A)
    A_T_A = matrix_multiplication(A_T, A)
    identity = identity_matrix(len(A_T_A))
    return add_matrix(A_T_A, [[lambd * identity[i][j] for j in range(len(identity))] for i in range(len(identity))])

# 計算 Hessian 矩陣 和 梯度向量
def compute_hessian_and_gradient(A, y, w):
    A_transpose = transpose(A)  # A^T
    y_pred = matrix_multiplication(A, w)  # 預測值 y_pred = A * w
    residuals = [[y_pred[i][0] - y[i][0]] for i in range(len(y))]  # (A*w - y)
    
    gradient = matrix_multiplication(A_transpose, residuals)  # 梯度 g = A^T (A*w - y)
    hessian = matrix_multiplication(A_transpose, A)  # Hessian 矩陣 H = A^T * A

    return gradient, hessian


def newton_method(x, y, degree, tol=1e-10, max_iter=100):
    A = polynomial_basis(x, degree)  # 建立 A 矩陣
    y_reshape = [[yi] for yi in y]  # y 轉換為矩陣
    w = build_zero_matrix(degree, 1)  # 初始化 w 為 0

    for _ in range(max_iter):
        gradient, hessian = compute_hessian_and_gradient(A, y_reshape, w)
        hessian_inv = inverse_matrix_LU(hessian)  # 使用 LU 分解計算逆矩陣
        delta_w = matrix_multiplication(hessian_inv, gradient)  # H^{-1} * g
        w = [[w[i][0] - delta_w[i][0]] for i in range(degree)]  # 更新 w
        
        # 判斷是否收斂
        if np.linalg.norm([delta_w[i][0] for i in range(degree)]) < tol:
            break

    y_pred = matrix_multiplication(A, w)
    total_error = mean_squared_error(y_pred, y_reshape)
    return [c[0] for c in w], total_error


# MSE
def mean_squared_error(y_pred, y):
    return sum((y_pred[i][0] - y[i][0]) ** 2 for i in range(len(y)))

# LSE 方法 (最小平方誤差)w = ( A^T * A + lambda*I)^(-1) * A^T * b
def rLSE(x, y, degree, lambd):
    A = polynomial_basis(x, degree)#建立多項式矩陣𝐴
    A_transpose = transpose(A)#A^T(轉置矩陣)
    A_transpose_A = matrix_multiplication(A_transpose, A)#A^T*A
    y_reshape = [[yi] for yi in y]#y 轉換為矩陣
    A_transpose_y = matrix_multiplication(A_transpose, y_reshape)#A^T*b
    identity = identity_matrix(len(A_transpose_A))#建立單位矩陣 I(A^T*A)
    reg_matrix = add_matrix(A_transpose_A, [[lambd * identity[i][j] for j in range(len(identity))] for i in range(len(identity))])#A^T*A+lambda*I
    coefficients = LU_solve_A_invert(reg_matrix, A_transpose_y)#求w
    y_pred = matrix_multiplication(A, coefficients)#y=w0+w1*x+w2*x
    total_error = mean_squared_error(y_pred, y_reshape)
    return [c[0] for c in coefficients], total_error

#steepest_descent w=w-alpha *gradient
def steepest_descent(x, y, degree, lambd, learning_rate=1e-4, tol=1e-6, max_iter=10000):
    A = polynomial_basis(x, degree)  # 建立多項式矩陣 A
    A_transpose = transpose(A)  # A^T
    A_transpose_A = matrix_multiplication(A_transpose, A)  # A^T * A
    y_reshape = [[yi] for yi in y]  # y 轉換為列向量
    A_transpose_y = matrix_multiplication(A_transpose, y_reshape)  # A^T * y
    coefficients = [[0] for _ in range(degree)]  # 初始化 w 為 0
    
    for _ in range(max_iter):
        y_pred = matrix_multiplication(A, coefficients)  # 𝑦̂ = A * w
        residuals = [[y_pred[i][0] - y_reshape[i][0]] for i in range(len(y_reshape))]  # 誤差 (A*w - y)
        gradient = matrix_multiplication(A_transpose, residuals)  # ▽J(w) = A^T * (A*w - y)
        
        # 加上正則化項 lambda * w
        gradient = matrix_multiplication(A_transpose, residuals)
        for i in range(degree):
            gradient[i][0] = 2 * gradient[i][0] / len(A)

        
        # 檢查 NaN
        if any(np.isnan(g[0]) for g in gradient):
            print("NaN detected in gradient, stopping iteration.")
            break

        # 更新 w = w - alpha * ▽J(w)
        for i in range(degree):
            coefficients[i][0] -= learning_rate * gradient[i][0]
        
        # 檢查收斂條件
        if np.linalg.norm([g[0] for g in gradient]) < tol:
            break
    
    y_pred = matrix_multiplication(A, coefficients)
    total_error = mean_squared_error(y_pred, y_reshape)
    
    # 檢查 NaN
    if any(np.isnan(c[0]) for c in coefficients):
        print("NaN detected in coefficients, returning zeros.")
        return [0] * degree, float("inf")  # 避免 NaN，返回 0 和無限誤差
    
    return [c[0] for c in coefficients], total_error



# 來畫圖吧
def plot_regression_curve(x, y, coefficients, degree, lambd, method):
    plt.clf()  # 清除舊圖像，避免多次疊加
    plt.scatter(x, y, label="Data points", color="blue")
    x_line = np.linspace(min(x) - 1, max(x) + 1, 100)
    basis_matrix = polynomial_basis(x_line, degree)
    y_line = np.dot(basis_matrix, coefficients)
    plt.plot(x_line, y_line, color="red", label="Fitted polynomial curve")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.title(f"{method}: Polynomial Regression (Degree {degree}) with \u03BB={lambd}")
    plt.savefig(f"/data/yutinghu/ML_HW1{method}_output.png")
    plt.show()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-f", "--file_path", type=str, required=True)
    parser.add_argument("-d", "--degree", type=int, default=2)
    parser.add_argument("-l", "--lambd", type=float, default=1.0)
    args = parser.parse_args()
    
    with open(args.file_path, 'r') as f:
        data = [list(map(float, line.strip().split(','))) for line in f.readlines()]
    x, y = [row[0] for row in data], [row[1] for row in data]
    
    print("LSE:")#呼叫 最小平方誤差法 (LSE) 計算回歸係數 coefficients 和 總誤差 error
    coefficients, error = rLSE(x, y, args.degree, args.lambd)
    print(f"Fitting line: {' + '.join(f'{c:.10f}x^{i}' for i, c in enumerate(coefficients))}")
    print(f"Total error: {error:.10f}")
    plot_regression_curve(x, y, coefficients, args.degree, args.lambd, "LSE")
    
    print("Steepest Descent:")
    coefficients, error = steepest_descent(x, y, args.degree, args.lambd)
    print(f"Fitting line: {' + '.join(f'{c:.10f}x^{i}' for i, c in enumerate(coefficients))}")
    print(f"Total error: {error:.10f}")
    plot_regression_curve(x, y, coefficients, args.degree, args.lambd, "SteepestDescent")

    print("Newton's Method:")
    coefficients, error = newton_method(x, y, args.degree, args.lambd)
    print(f"Fitting line: {' + '.join(f'{c:.10f}x^{i}' for i, c in enumerate(coefficients))}")
    print(f"Total error: {error:.10f}")
    plot_regression_curve(x, y, coefficients, args.degree, args.lambd, "Newton")

if __name__ == "__main__":
    main()
