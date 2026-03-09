import numpy as np
import matplotlib.pyplot as plt
import os
from random_data_generator import polynomial_basis

def initialize_prior(b, dimension):
    cov_init = np.identity(dimension) / b       # 先驗協方差
    lambda_init = np.linalg.inv(cov_init)       # 先驗精確度矩陣 S0^-1
    mean_init = np.zeros((dimension, 1))        # 先驗平均 m0
    return lambda_init, mean_init

def design_matrix_func(n):
    return lambda x: np.array([x**i for i in range(n)]).reshape(1, -1) #ϕ(x)=[1,x,x^2,…,x^(n−1)]

def update_posterior(phi_x, a, prior_lambda, prior_mean, y): #ϕ(x)/ 雜訊變異數/ 上一次的精確度矩陣/ 上一次的平均/ 對應這筆資料的標籤（也就是 t）

    post_lambda = prior_lambda + (1 / a) * (phi_x.T @ phi_x)#更新精確度矩陣  post_lambda = prior_lambda + (1 / a) * (ϕ(x)^T * ϕ(x))
    post_cov = np.linalg.inv(post_lambda) #計算共變異數 SN = post_lambda ^-1
    post_mean = post_cov @ ((1 / a) * phi_x.T * y + prior_lambda @ prior_mean) # 更新後驗平均
    return post_lambda, post_cov, post_mean

def predictive_distribution(phi_x, post_cov, post_mean, a): #p(t|x,D) = N(mean(x), var(x)) 計算預測分佈

    mean_pred = (phi_x @ post_mean).item(0) # mean(x) = ϕ(x)^T * mN
    var_pred = a + (phi_x @ post_cov @ phi_x.T).item(0) # var(x) = a + ϕ(x)^T * SN * ϕ(x)
    return mean_pred, var_pred

def bayes_linear_regression(b, n, a, w, threshold=1e-6): #precision/ 模型維度/ 雜訊/ 參數/ 門檻
    
    prior_lambda_, prior_mean = initialize_prior(b, n) # 先驗精確度矩陣 Λ0/ 先驗平均m0
    phi = design_matrix_func(n) # ϕ(x)
    
    
    x_storage, y_storage = [], [] # 儲存所有產生過的資料點
    prev_var_pred = None  # 上一輪預測變異數，用來判斷收斂
    epochs = 0

    while epochs < 1000:
        x_val, y_val = polynomial_basis(n, a, w)# 產生x,t資料點（有雜訊）
        x_storage.append(x_val)
        y_storage.append(y_val)

        
        phi_x = phi(x_val) # 計算ϕ(x)
        
        posterior_lambda_, posterior_cov, posterior_mean = update_posterior( # 更新後驗
            phi_x, a, prior_lambda_, prior_mean, y_val
        )
        
        #  計算預測分佈
        mean_pred, var_pred = predictive_distribution(phi_x, posterior_cov, posterior_mean, a)
        
        # 判斷收斂
        if prev_var_pred is not None:
            if abs(var_pred - prev_var_pred) < threshold:#mean也要看！！
                break
        prev_var_pred = var_pred
        
        # 更新先驗為後驗（Bayes）
        prior_lambda_ = posterior_lambda_
        prior_mean = posterior_mean
        
        epochs += 1
        
        print("Add data point ({}, {}):".format(x_val, y_val))
        print()
        print("Posterior mean:")
        print(posterior_mean)
        print()
        print("Posterior variance:")
        print(posterior_cov)
        print()
        print("Predictive distribution ~ N({:.5f}, {:.5f})".format(mean_pred, var_pred))
        print()

    print("Total number of iterations: ", epochs)
    
    # === Visualization ===
    xs = np.linspace(-1, 1, 100)
    phi_all = np.array([phi(xi) for xi in xs]).squeeze()

    mean_preds = []
    var_preds = []
    for xi in xs:
        phi_xi = phi(xi)
        mean_pred, var_pred = predictive_distribution(phi_xi, posterior_cov, posterior_mean, a)
        mean_preds.append(mean_pred)
        var_preds.append(var_pred)  # 標準差

    # 真實函數（不加雜訊）
    true_ys = [np.dot(w, [x**i for i in range(n)]) for x in xs]

    # 確保目錄存在
    os.makedirs("/data/yutinghu/ML_HW3", exist_ok=True)

    plt.figure(figsize=(10, 6))
    plt.title("Bayesian Linear Regression")
    plt.plot(xs, true_ys, label="Ground Truth", linestyle="--")
    plt.plot(xs, mean_preds, label="Predictive Mean", color="black")
    plt.fill_between(xs, 
                     np.array(mean_preds) - np.array(var_preds),
                     np.array(mean_preds) + np.array(var_preds),
                     color='red', alpha=0.3, label="±1 Variance")
    plt.scatter(x_storage, y_storage, color="blue", label="Observed Data", s=20)
    plt.xlabel("x")
    plt.ylabel("t")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("/data/yutinghu/ML_HW3/bayesian_regression.png")
    plt.close()

if __name__ == "__main__":
    b = 1
    n = 3
    a = 3
    w = [1, 2, 3]
    bayes_linear_regression(b, n, a, w)