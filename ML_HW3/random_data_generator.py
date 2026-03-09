import numpy as np

def univariate_gaussian (mean, std):
    u1 = np.random.uniform(0, 1) #從 [0,1] 的均勻分佈中各抽一個數字u1 u2
    u2 = np.random.uniform(0, 1)
    z1 = np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2) #把u1 u2轉成常態分佈的一筆資料z1
    
    return mean + np.sqrt(std) * z1 #z1做線性變換成 N(mean,std) #std 實際上是 variance，要開根號

def polynomial_basis(n, a, w):
    assert len(w) == n, "Length of w must be equal to n"

    x = np.random.uniform(-1, 1) #雖機抽x[-1, 1]
    phi = np.stack([x**i for i in range(n)]) #建立多項式基底向量 ϕ(x)=[1,x,x^2,…,x^(n−1)]
    e = univariate_gaussian(0, a) #從常態分佈N(0, a)抽一個雜訊e
    
    return x, float(np.dot(w, phi) + e) #t = w^T * ϕ(x) + ϵ 回傳一筆資料點(x, t)


if __name__ == "__main__":
    m = 0
    s = 1
    print(univariate_gaussian(m, s))

    n = 3 #基底個數 M
    a = 1 #噪音標準差 σ
    w = [1, 2, 3] #欲產生資料點數量 N
    print(polynomial_basis(n, a, w))