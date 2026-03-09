import numpy as np
import math

def beta_binomial_likelihood(a, b, num_heads, num_tails):
    """
    計算 Beta-Binomial likelihood
    """
    total_flips = num_heads + num_tails #0+1
    if total_flips == 0:
        return 1  # 如果沒有任何投擲，返回 1
    
    # 使用 Beta 分佈的最大似然估計 
    # P(x|θ) = C(n,k) * θ^k * (1-θ)^(n-k)
    likelihood = math.comb(total_flips, num_heads) * (num_heads / total_flips) ** num_heads * (num_tails / total_flips) ** num_tails
    return likelihood

def process_coin_tosses(data, a_init, b_init, case_num):
    """
    Beta 分佈的Online Learning，輸出格式化結果
    """
    a, b = a_init, b_init
    print(f"Case {case_num}: a = {a_init}, b = {b_init}")
    
    for i, line in enumerate(data):
        line = line.strip()
        num_heads = line.count('0') #正面次數
        num_tails = line.count('1') #反面次數
        
        likelihood = beta_binomial_likelihood(a, b, num_heads, num_tails)#beta_binomial_likelihood() 計算 a, b 值，看這組 0 和 1 的機率
        
        print(f"case {i+1}: {line}")
        print(f"Likelihood: {likelihood}")
        print(f"Betaprior: a={a} b={b}")
        
        # 更新 Beta 分佈
        b += num_heads
        a += num_tails
        
        print(f"Beta posterior: a = {a} b = {b}")

def main():
    # 模擬輸入的硬幣拋擲數據
    coin_toss_data = [
        "0101010101001011010101",
        "0110101",
        "010110101101",
        "0101101011101011010",
        "111101100011110",
        "101110111000110",
        "1010010111",
        "11101110110",
        "01000111101",
        "110100111",
        "01101010111"
    ]
    
    # 測試兩組不同的先驗值 (a, b)
    process_coin_tosses(coin_toss_data, a_init=0, b_init=0, case_num=1)
    process_coin_tosses(coin_toss_data, a_init=10, b_init=1, case_num=2)
    
if __name__ == "__main__":
    main()
