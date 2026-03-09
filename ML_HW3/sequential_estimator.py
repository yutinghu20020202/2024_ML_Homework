from random_data_generator import univariate_gaussian

def sequential_estimator(m, s, threshold= 1e-1):
    print("Sequential Estimator")
    print("=================================")
    print()
    epoch, mean, M2, old_mean, old_var= 0, 0., 0, float('inf'), float('inf')
    '''epoch：資料點數量/ mean：即時平均估計/ M2：用來計算變異數的平方差總和'''
    
    while True:
        epoch += 1
        x = univariate_gaussian(m, s) #抽一筆新資料點from N(m, s)
        '''M2 = sigma(xi - mean)^2'''
        delta = x - mean # 新資料和舊平均的差
        mean += delta / epoch# 更新平均
        delta2 = x - mean # 新資料和新平均的差
        M2 += delta * delta2 # 更新平方差總和 
        var = M2 / (epoch) if epoch > 1 else 0 # var = M2/n (母體變異數)
        print(f"Add data point: {x}")
        print(f"Mean = {mean} Variance = {var}")
        if abs(mean - old_mean) < threshold and abs(var - old_var) < threshold:
            break #更新資料<threshold stop
        old_mean, old_var = mean, var

        

if __name__ == "__main__":
    sequential_estimator(3, 5.0, 1e-2)