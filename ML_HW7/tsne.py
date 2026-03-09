import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import os

output_dir = "/data/yutinghu/ML_HW7/gif_frames_tsne"
os.makedirs(output_dir, exist_ok=True)

def Hbeta(D=np.array([]), beta=1.0):
    P = np.exp(-D.copy() * beta)
    sumP = sum(P)
    H = np.log(sumP) + beta * np.sum(D * P) / sumP
    P = P / sumP
    return H, P

def x2p(X=np.array([]), tol=1e-5, perplexity=30.0):
    (n, d) = X.shape
    sum_X = np.sum(np.square(X), 1)
    D = np.add(np.add(-2 * np.dot(X, X.T), sum_X).T, sum_X)
    P = np.zeros((n, n))
    beta = np.ones((n, 1))
    logU = np.log(perplexity)
    for i in range(n):
        if i % 500 == 0:
            print("Computing P-values for point %d of %d..." % (i, n))
        Di = D[i, np.concatenate((np.r_[0:i], np.r_[i+1:n]))]
        (H, thisP) = Hbeta(Di, beta[i])
        Hdiff = H - logU
        tries = 0
        betamin, betamax = -np.inf, np.inf
        while np.abs(Hdiff) > tol and tries < 50:
            if Hdiff > 0:
                betamin = beta[i].copy()
                beta[i] = beta[i] * 2. if betamax in [np.inf, -np.inf] else (beta[i] + betamax) / 2.
            else:
                betamax = beta[i].copy()
                beta[i] = beta[i] / 2. if betamin in [np.inf, -np.inf] else (beta[i] + betamin) / 2.
            (H, thisP) = Hbeta(Di, beta[i])
            Hdiff = H - logU
            tries += 1
        P[i, np.concatenate((np.r_[0:i], np.r_[i+1:n]))] = thisP
    print("Mean value of sigma: %f" % np.mean(np.sqrt(1 / beta)))
    return P

def pca(X=np.array([]), no_dims=50):
    (n, d) = X.shape
    X = X - np.tile(np.mean(X, 0), (n, 1))
    (l, M) = np.linalg.eig(np.dot(X.T, X))
    Y = np.dot(X, M[:, 0:no_dims])
    return Y

def tsne(X=np.array([]), no_dims=2, initial_dims=50, perplexity=30.0):
    X = pca(X, initial_dims).real
    (n, d) = X.shape
    max_iter = 1000
    initial_momentum = 0.5
    final_momentum = 0.8
    eta = 500
    min_gain = 0.01
    Y = np.random.randn(n, no_dims)
    dY = np.zeros((n, no_dims))
    iY = np.zeros((n, no_dims))_
    gains = np.ones((n, no_dims))

    P = x2p(X, 1e-5, perplexity)
    P = P + np.transpose(P)
    P = P / np.sum(P)
    P = P * 4.
    P = np.maximum(P, 1e-12)

    for iter in range(max_iter):
        sum_Y = np.sum(np.square(Y), 1)
        num = -2. * np.dot(Y, Y.T)
        num = 1. / (1. + np.add(np.add(num, sum_Y).T, sum_Y))
        num[range(n), range(n)] = 0.
        Q = num / np.sum(num)
        Q = np.maximum(Q, 1e-12)

        PQ = P - Q
        for i in range(n):
            dY[i, :] = np.sum(np.tile(PQ[:, i] * num[:, i], (no_dims, 1)).T * (Y[i, :] - Y), 0)

        momentum = initial_momentum if iter < 20 else final_momentum
        gains = (gains + 0.2) * ((dY > 0.) != (iY > 0.)) + \
                (gains * 0.8) * ((dY > 0.) == (iY > 0.))
        gains[gains < min_gain] = min_gain
        iY = momentum * iY - eta * (gains * dY)
        Y = Y + iY
        Y = Y - np.tile(np.mean(Y, 0), (n, 1))

        if (iter + 1) % 10 == 0:
            C = np.sum(P * np.log(P / Q))
            print("Iteration %d: error is %f" % (iter + 1, C))

        if iter == 100:
            P = P / 4.

        if iter % 50 == 0 or iter == max_iter - 1:
            fig = plt.figure(figsize=(6, 5))
            plt.scatter(Y[:, 0], Y[:, 1], c=labels, cmap="tab10", s=10)
            plt.title(f"t-SNE Iter {iter}")_
            plt.axis('off')
            fig.savefig(f"{output_dir}/frame_{iter:04d}.png")
            plt.close()

    return Y, P, Q

def visualize_similarity_distribution(P, Q, title_prefix, save_path):
    P_flat = P[np.triu_indices_from(P, k=1)]
    Q_flat = Q[np.triu_indices_from(Q, k=1)]
    P_flat = P_flat[P_flat > 1e-12]
    Q_flat = Q_flat[Q_flat > 1e-12]

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.hist(P_flat, bins=100, color='skyblue')
    plt.xscale("log")
    plt.yscale("log")
    plt.title(f"{title_prefix} - High-D (P_ij)")
    plt.xlabel("P_ij (log)")
    plt.ylabel("Frequency")

    plt.subplot(1, 2, 2)
    plt.hist(Q_flat, bins=100, color='salmon')
    plt.xscale("log")
    plt.yscale("log")
    plt.title(f"{title_prefix} - Low-D (Q_ij)")
    plt.xlabel("Q_ij (log)")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def make_gif(frame_folder, output_path, fps=5):
    frames = sorted([os.path.join(frame_folder, f) for f in os.listdir(frame_folder) if f.endswith(".png")])
    images = [imageio.imread(f) for f in frames]
    imageio.mimsave(output_path, images, fps=fps)

if __name__ == "__main__":
    print("Running t-SNE on MNIST...")
    X = np.loadtxt("/data/yutinghu/ML_HW7/tsne_python/mnist2500_X.txt")
    labels = np.loadtxt("/data/yutinghu/ML_HW7/tsne_python/mnist2500_labels.txt")
    Y, P, Q = tsne(X, 2, 50, 20.0)
    '''
    # 靜態圖
    plt.scatter(Y[:, 0], Y[:, 1], c=labels, cmap="tab10", s=10)
    plt.title("t-SNE")
    plt.savefig("/data/yutinghu/ML_HW7/tsne_result.png")
    plt.show()

    # 相似度分布圖
    visualize_similarity_distribution(P, Q, "t-SNE", "/data/yutinghu/ML_HW7/tsne_similarity_hist.png")

    # 動圖
    make_gif("/data/yutinghu/ML_HW7/gif_frames_tsne", "/data/yutinghu/ML_HW7/tsne_result.gif")
    '''
    perplexities = [5, 30, 50, 100]
    for perp in perplexities:
        print(f"\nRunning t-SNE with perplexity = {perp}")
        Y, P, Q = tsne(X, 2, 50, perplexity=perp)

        plt.scatter(Y[:, 0], Y[:, 1], c=labels, cmap="tab10", s=10)
        plt.title(f"t-SNE (perplexity={perp})")
        plt.savefig(f"/data/yutinghu/ML_HW7/tsne_result_perp{perp}.png")
        plt.close()
        
        # 👉 分群 2D 點圖（彩色標籤）
        plt.figure(figsize=(6, 5))
        plt.scatter(Y[:, 0], Y[:, 1], c=labels, cmap="tab10", s=10)
        plt.title(f"t-SNE (perplexity = {perp})")
        plt.axis("off")
        plt.savefig(f"/data/yutinghu/ML_HW7/tsne_result_perp{perp}.png")
        plt.close()

        # 👉 相似度分布（可選）
        visualize_similarity_distribution(
            P, Q,
            title_prefix=f"t-SNE (perplexity = {perp})",
            save_path=f"/data/yutinghu/ML_HW7/tsne_similarity_hist_perp{perp}.png"
        )
        
