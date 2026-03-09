import numpy as np
import struct
import matplotlib.pyplot as plt


def read_images(path):
    with open(path, 'rb') as f:
        _, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        images = np.fromfile(f, dtype=np.uint8).reshape(num_images, rows * cols)
    return images # 把所有 pixel 讀成 1D array，轉成 (N, 784) 的 numpy array


def read_labels(path):
    with open(path, 'rb') as f:
        _, _ = struct.unpack(">II", f.read(8))
        labels = np.fromfile(f, dtype=np.uint8)
    return labels # 讀 label 的前 8 bytes 跳過，再把剩下的每個 label 讀成一個 uint8 array


def visualize_digits(prob_matrix, mapping, ground_truth=False):
    for digit in range(10):
        if ground_truth:
            print("Labeled", end=" ")
        print(f"Class {digit}:")
        pixel_probs = prob_matrix[mapping[digit]] # 哪群是幾號數字
        for row in range(28): # 把 784 維的一維向量，還原成 28x28 的格式
            for col in range(28):
                val = pixel_probs[row * 28 + col]
                print("1" if val >= 0.5 else "0", end=" ") #每個 pixel 的機率 >= 0.5 就印 1（代表黑點）
            print()
        print()


#用真實 label 和 EM 算出來的責任度 w 去對應哪個 cluster 是哪個數字
def assign_clusters(true_labels, responsibilities):
    cluster_table = np.zeros((10, 10))
    mapping = np.zeros(10, dtype=int)

    # 統計每個真實數字落在哪些 cluster 中最多
    for i in range(len(true_labels)):
        real = true_labels[i]
        cluster = np.argmax(responsibilities[i]) #每筆資料屬於每個 cluster 的機率
        cluster_table[real][cluster] += 1 #代表真實是數字 i 的資料，有多少被分到 cluster j

    # 找出最合理的 cluster ↔ 數字
    for _ in range(10):
        max_idx = np.argmax(cluster_table)# 找出最大值的 index
        real, cluster = divmod(max_idx, 10) # 把一維 index 還原成二維座標：行（數字）+ 列（cluster）
        mapping[real] = cluster
        cluster_table[real, :] = 0
        cluster_table[:, cluster] = 0 #把mapping記下來，要記得清空喔不然會重複用到

    return mapping


# 計算每個數字混淆矩陣
def evaluate(true_labels, responsibilities, mapping, iteration):
    cm = np.zeros((10, 2, 2))  # Confusion matrix for each digit
    correct = 0

    for i in range(len(true_labels)):
        # 先找出每筆資料最有可能的 cluster（argmax），再用 mapping 對應回實際數字
        pred_cluster = np.argmax(responsibilities[i])
        pred_digit = np.where(mapping == pred_cluster)[0][0]
        true_digit = true_labels[i]

        for d in range(10):
            if true_digit == d:
                if pred_digit == d:
                    cm[d][0][0] += 1  # TP
                    correct += 1
                else:
                    cm[d][0][1] += 1  # FN
            else:
                if pred_digit == d:
                    cm[d][1][0] += 1  # FP
                else:
                    cm[d][1][1] += 1  # TN

    for d in range(10):
        TP, FN = cm[d][0]
        FP, TN = cm[d][1]
        sensitivity = TP / (TP + FN + 1e-10)
        specificity = TN / (TN + FP + 1e-10)

        print("-" * 72)
        print(f"Confusion Matrix for digit {d}")
        print(f"\t\tPredict {d}\tNot {d}")
        print(f"Is {d}:\t\t{int(TP)}\t\t{int(FN)}")
        print(f"Isn't {d}:\t{int(FP)}\t\t{int(TN)}")
        print(f"Sensitivity: {sensitivity:.4f}")
        print(f"Specificity: {specificity:.4f}\n")

    total = len(true_labels)
    print(f"Total Iterations: {iteration}")
    print(f"Total Accuracy: {correct / total:.4f}")
    print(f"Total Error Rate: {1 - correct / total:.4f}")


def em(images, labels, max_iter=20, tol=20):
    N, D = images.shape
    images = images // 128  # binarize 灰階 0~255 的值轉成 0/1

    # initialization
    p = np.random.rand(10, D) / 3 # 初始化每群的 pixel 機率值 p
    p[p < 1e-2] = 1e-2 # 避免為 0，最低設定 0.01
    lambdas = np.ones(10) * 0.1 # 每群的權重（初始設為 0.1）
    prev_p = np.zeros_like(p) #上一次的 p，用來檢查收斂
    w = np.zeros((N, 10)) #N 筆資料對 10 個群的責任度

    # center bias 把中心的像素偏高一點，讓初始分布比較像數字形狀
    for k in range(10):
        for i in range(4, 24):
            p[k, i * 28 + 4: i * 28 + 24] += 0.2

    for iteration in range(1, max_iter + 1):
        # E-step
        for i in range(N):
            likelihood = lambdas * np.prod(p ** images[i] * (1 - p) ** (1 - images[i]), axis=1) # 計算每筆資料對每個群的機率
            w[i] = likelihood / np.sum(likelihood)

        # M-step 用權重更新每群的機率參數和 lambdas(加權平均)
        w_sum = w.sum(axis=0)
        lambdas = w_sum / N
        p = (w.T @ images) / w_sum[:, None]

        diff = np.sum(np.abs(p - prev_p))
        prev_p = p.copy() #看新的 p 和舊的差距有多大

        print(f"Iteration {iteration}, Difference: {diff:.2f}")
        print("-" * 72)
        visualize_digits(p, list(range(10)))

        if diff < tol:
            break

    # final output
    print("-" * 72)
    mapping = assign_clusters(labels, w)
    visualize_digits(p, mapping, ground_truth=True)
    evaluate(labels, w, mapping, iteration)


def main():
    images = read_images('/data/yutinghu/ML_HW4/train-images.idx3-ubyte_')
    labels = read_labels('/data/yutinghu/ML_HW4/train-labels.idx1-ubyte_')
    em(images, labels)


if __name__ == '__main__':
    main()
