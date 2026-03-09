import numpy as np
import struct
import math
import sys
import time

def progress_bar(current, total, bar_length=30):
    fraction = current / total
    fraction = min(max(fraction, 0), 1)
    filled_length = int(bar_length * fraction)
    bar = '█' * filled_length + '-' * (bar_length - filled_length)
    percent = fraction * 100
    sys.stdout.write(f'\r|{bar}| {percent:.1f}% Completed')
    sys.stdout.flush()

def load_data(image_file, label_file):
    with open(label_file, 'rb') as label:
        label.read(8)
        labels = np.frombuffer(label.read(), dtype=np.uint8)
    with open(image_file, 'rb') as img:
        img.read(16)
        images = np.frombuffer(img.read(), dtype=np.uint8).reshape(-1, 28, 28)#reshape 成 (N, 28, 28)
    return images, labels

#先驗機率
def calculate_priors(labels):
    num = len(labels) # 算樣本數
    priors = np.bincount(labels) / num # P(Y) 先驗機率
    return priors

#離散像素機率
def calculate_discrete_probabilities(images, labels):
    pixel_bins = {(row, col): np.zeros((10, 32)) for row in range(28) for col in range(28)}
    for i, img in enumerate(images): #據 label 記錄像素點的值所屬的區間（bins）
        label = labels[i]
        for row in range(28):
            for col in range(28):
                bin_idx = img[row, col] // 8 # 分成 32 組 (0-255 -> 0-31)
                pixel_bins[(row, col)][label, bin_idx] += 1
    for key in pixel_bins: #拉普拉斯平滑 避免機率為 0 
        sum_counts = np.sum(pixel_bins[key], axis=1, keepdims=True) #每個數字在該像素上的總頻率
        pixel_bins[key] = (pixel_bins[key] + 1) / (sum_counts + 32) #P(X∣Y) = (count+1) / (total+32)
    return pixel_bins

#連續機率（高斯模型）
def calculate_continuous_probabilities(images, labels):
    pixel_params = {(row, col): np.zeros((10, 2)) for row in range(28) for col in range(28)}
    for r in range(28):
        for c in range(28):
            for label in range(10):
                pixels = images[labels == label][:, r, c]
                pixel_params[(r, c)][label, 0] = np.mean(pixels) #像素的均值
                pixel_params[(r, c)][label, 1] = np.var(pixels) + 1e-6 #像素的變異數 #避免 0
    return pixel_params

#高斯機率密度函數 P(X∣Y) = 1 / (√2πVar) * e^(-((X-μ)^2) / 2Var^2)
def gaussian_pdf(x, mean, var):
    factor = 1 / ((2 * np.pi * var) ** 0.5)
    function = np.exp(-((x - mean) ** 2) / (2 * var))
    return factor * function

#預測數字
def predict(images, labels, priors, pixel_probs, mode): #據 mode（離散或連續）計算對數後驗機率 logP(Y∣X)
    predictions = []
    total_images = len(images)
    
    for i, (img, label) in enumerate(zip(images, labels)):
        log_probs = np.log(priors)  # 初始化為先驗對數 log(P(Y))

        for row in range(28):
            for col in range(28):
                if mode == 'discrete':#離散模式：查表獲機率
                    bin_idx = img[row, col] // 8
                    prob = pixel_probs[(row, col)][:, bin_idx]
                    log_probs += np.log(prob) #logP(Y|X) = logP(Y) + ΣlogP(X|Y)
                else: #連續模式：用高斯 PDF 計算機率
                    mean_var = pixel_probs[(row, col)]
                    prob = gaussian_pdf(img[row, col], mean_var[:, 0], mean_var[:, 1])
                    log_probs += np.log(prob + 1e-10)  # 避免 log(0) #logP(Y|X) = logP(Y) + ΣlogP(X|Y)

        log_probs = -(log_probs)
        posterior_probs = log_probs / np.sum(log_probs)

        predicted_label = np.argmin(posterior_probs)  # 取最大機率的數字類別

        print("Posterior Probabilities (normalized):")
        for c, prob in enumerate(posterior_probs):
            print(f"Class {c}: {prob:.17f}")
        
        print(f"Prediction: {predicted_label}, Answer: {label}\n")
        
        predictions.append(predicted_label)
        progress_bar(i + 1, total_images)
    
    print("\nPrediction completed!")
    return np.array(predictions)


#模型準確度 1-accuracy
def evaluate(test_images, test_labels, priors, pixel_probs, mode):
    predictions = predict(test_images, test_labels, priors, pixel_probs, mode)
    accuracy = np.mean(predictions == test_labels[:len(predictions)])
    print(f'Error rate: {1 - accuracy:.4f}')

def generate_imagination(pixel_probs, mode):
    print("Imagination of numbers in Bayesian classifier:")
    for digit in range(10): #0-9 這 10 個數字生成代表性圖像
        img = np.zeros((28,28))
        for row in range(28):
            for col in range(28):
                if mode == 'discrete':
                    #np.argmax(pixel_probs[(row, col)][digit])最可能的灰度區間（0-31）
                    #pixel_probs[(row, col)][digit] 是該像素在 數字 digit 下的機率分佈
                    #若該值大於等於 16（代表較亮），則設為 1（白色），否則設為 0（黑色）
                    img[row, col] = 1 if np.argmax(pixel_probs[(row, col)][digit]) >= 16 else 0 
                else:
                    #若該均值大於 128（即該數字在該像素點的平均亮度較高），則該點設為 1（白色），否則設為 0（黑色）
                    img[row, col] = 1 if pixel_probs[(row, col)][digit, 0] >= 128 else 0
        print(f'Digit {digit}:')
        for row in img:
            print("".join([str(int(x)) for x in row]))

# 設定檔案路徑
train_image_file = "/data/yutinghu/ML_HW2/train-images.idx3-ubyte_."
train_label_file = "/data/yutinghu/ML_HW2/train-labels.idx1-ubyte_."
test_image_file = "/data/yutinghu/ML_HW2/t10k-images.idx3-ubyte_."
test_label_file = "/data/yutinghu/ML_HW2/t10k-labels.idx1-ubyte_."

# 載入數據
train_images, train_labels = load_data(train_image_file, train_label_file)
test_images, test_labels = load_data(test_image_file, test_label_file)

# 訓練模型
priors = calculate_priors(train_labels)
mode = 'continuous'  # 可切換 'discrete' 或 'continuous'
if mode == 'discrete':
    pixel_probs = calculate_discrete_probabilities(train_images, train_labels)
else:
    pixel_probs = calculate_continuous_probabilities(train_images, train_labels)

evaluate(test_images, test_labels, priors, pixel_probs, mode)
generate_imagination(pixel_probs, mode)
