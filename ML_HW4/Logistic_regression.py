import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(suppress=True)

#高斯分佈的隨機數
def univariate_gaussian(mean, std): #Box-Muller
    u1 = np.random.uniform(0, 1)
    u2 = np.random.uniform(0, 1)
    z1 = np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)
    return mean + np.sqrt(std) * z1  # std 其實是 variance，要開根號

#根據高斯參數產生多筆資料
def generate_data(num, m, v):
    return [univariate_gaussian(m, v) for _ in range(num)]

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

#顯示結果（畫圖 + 計算混淆矩陣）
def show_result(ax, title, A, y, w):
    class0_points = []
    class1_points = []

    c11, c12, c21, c22 = 0, 0, 0, 0

    for i in range(A.shape[0]):
        x_i = A[i]
        y_true = y[i, 0]  # 0 or 1
        y_pred = int(x_i @ w >= 0)

        if y_pred == 0:
            class0_points.append(x_i[1:])
            if y_true == 0:
                c11 += 1  # Predict cluster 0, Is cluster 0 #tn
            else:
                c21 += 1  # Predict cluster 0, Is cluster 1 #fp
        else:
            class1_points.append(x_i[1:])
            if y_true == 1:
                c22 += 1  # Predict cluster 1, Is cluster 1 #tp
            else:
                c12 += 1  # Predict cluster 1, Is cluster 0 #fn

    class0_points = np.array(class0_points)
    class1_points = np.array(class1_points)

    ax.set_title(title)
    if len(class0_points) > 0: #如果class有點就畫出來
        ax.plot(class0_points[:, 0], class0_points[:, 1], 'ro', label='Predict: cluster 1')
    if len(class1_points) > 0:
        ax.plot(class1_points[:, 0], class1_points[:, 1], 'bo', label='Predict: cluster 2')


    # 輸出
    print(f'\n{title}:')
    print('w =')
    for i in range(w.shape[0]):
        print(f'  {w[i, 0]}')

    print('\nConfusion Matrix:')
    print(f"\t\t\tPredict cluster 1\tPredict cluster 2")
    print(f"Is cluster 1\t\t{c11}\t\t\t{c12}")
    print(f"Is cluster 2\t\t{c21}\t\t\t{c22}")

    sensitivity = c11 / (c11 + c12) if (c11 + c12) > 0 else 0  # for cluster 0
    specificity = c22 / (c22 + c21) if (c22 + c21) > 0 else 0  # for cluster 1
    print(f"Sensitivity (Successfully predict cluster 1): {sensitivity:.5f}")
    print(f"Specificity (Successfully predict cluster 2): {specificity:.5f}")



def gradient_descent(A, y, ax, lr=0.1, epsilon=1e-6, max_iter=1000):
    #w = np.random.rand(A.shape[1], 1)
    w = np.zeros((A.shape[1], 1))  # 初始化 w=0


    for _ in range(max_iter):
        z = A @ w #預測值
        prob = sigmoid(z)
        grad = A.T @ (prob - y)#梯度 

        w_new = w - lr * grad #theta = theta - alpha * gradient
        if np.linalg.norm(w_new - w) < epsilon:
            break #兩次theta差距小於epsilon就停止
        w = w_new

    show_result(ax, "Gradient Descent", A, y, w)
    return w

def newton_method(A, y, ax, lr=0.1, epsilon=1e-6, max_iter=1000):
    np.random.seed(1)  # 讓 Newton 用不同的初始 w
    w = np.random.rand(A.shape[1], 1)

    for _ in range(max_iter):
        z = A @ w #預測值
        sigma = sigmoid(z)
        R = np.diag((sigma * (1 - sigma)).flatten()) #R是對角矩陣，用來當Hessian中間像
        H = A.T @ R @ A #H = A^T * R * A
        grad = A.T @ (y - sigma)# 梯度 

        if np.linalg.det(H) == 0:
            update = lr * grad# Hessian 是奇異的（不能反轉），就退回用 gradient descent 更新方式
        else:
            update = lr * np.linalg.inv(H) @ grad

        w_new = w + update #theta = theta + H^(-1) * gradient
        if np.linalg.norm(w_new - w) < epsilon:
            break
        w = w_new

    show_result(ax, "Newton's Method", A, y, w)
    return w

def main():
    #np.random.seed(0)
    N = 50
    mx1, my1 = 1, 1
    mx2, my2 = 10, 10
    vx1, vy1 = 2, 2
    vx2, vy2 = 2, 2

    D1_x = generate_data(N, mx1, vx1)
    D1_y = generate_data(N, my1, vy1)
    D2_x = generate_data(N, mx2, vx2)
    D2_y = generate_data(N, my2, vy2)

    # 兩群資料組裝起來
    D1 = np.stack((D1_x, D1_y), axis=1)
    D2 = np.stack((D2_x, D2_y), axis=1)
    D = np.vstack((D1, D2))
    A = np.hstack((np.ones((2 * N, 1)), D))# 每一筆資料前面加一個常數 1，當作 bias
    y = np.vstack((np.zeros((N, 1)), np.ones((N, 1))))

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(15, 5))
    ax0.plot(D1[:, 0], D1[:, 1], 'ro', label='Class 0')
    ax0.plot(D2[:, 0], D2[:, 1], 'bo', label='Class 1')
    ax0.set_title("Ground Truth")
    ax0.legend()

    w_gd = gradient_descent(A, y, ax1)
    print("-" * 70)
    w_nm = newton_method(A, y, ax2)

    plt.tight_layout()
    plt.savefig("logistic_regression.png")

if __name__ == '__main__':
    main()
