import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import os

output_dir = "/data/yutinghu/ML_HW7/gif_frames_ssne"
os.makedirs(output_dir, exist_ok=True)

def Hbeta(D, beta=1.0):
    P = np.exp(-D * beta)
    sumP = np.sum(P)
    H = np.log(sumP) + beta * np.sum(D * P) / sumP
    P = P / sumP
    return H, P

def x2p(X, tol=1e-5, perplexity=30.0):
    print("Computing pairwise distances...")
    n, d = X.shape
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
    return P

def ssne(X, no_dims=2, initial_dims=50, perplexity=30.0):
    print("Preprocessing data using PCA...")
    X = X - np.mean(X, axis=0)
    cov = np.cov(X.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    X = X @ eigvecs[:, -initial_dims:]

    n, d = X.shape
    max_iter = 1000
    eta = 200
    Y = np.random.randn(n, no_dims)
    dY = np.zeros((n, no_dims))

    P = x2p(X, 1e-5, perplexity)
    P = (P + P.T) / (2 * n)
    P = np.maximum(P, 1e-12)

    for iter in range(max_iter):
        sum_Y = np.sum(np.square(Y), axis=1)
        D = np.add(np.add(-2 * np.dot(Y, Y.T), sum_Y).T, sum_Y)
        Q = np.exp(-D)
        Q[range(n), range(n)] = 0.
        Q /= np.sum(Q)
        Q = np.maximum(Q, 1e-12)
        PQ = P - Q
        for i in range(n):
            dY[i, :] = 4 * np.sum((PQ[:, i].reshape(-1, 1) * (Y[i, :] - Y)), axis=0)
        Y -= eta * dY
        Y -= np.mean(Y, axis=0)

        if iter % 100 == 0:
            cost = np.sum(P * np.log(P / Q))
            print(f"Iteration {iter}, error: {cost:.4f}")

        if iter % 50 == 0 or iter == max_iter - 1:
            fig = plt.figure(figsize=(6, 5))
            plt.scatter(Y[:, 0], Y[:, 1], c=labels, cmap="tab10", s=10)
            plt.title(f"sSNE Iter {iter}")
            plt.axis("off")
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
    X = np.loadtxt("/data/yutinghu/ML_HW7/tsne_python/mnist2500_X.txt")
    labels = np.loadtxt("/data/yutinghu/ML_HW7/tsne_python/mnist2500_labels.txt")

    Y, P, Q = ssne(X, no_dims=2, initial_dims=50, perplexity=30.0)
    '''
    plt.scatter(Y[:, 0], Y[:, 1], c=labels, cmap="tab10", s=10)
    plt.title("Symmetric SNE")
    plt.savefig("/data/yutinghu/ML_HW7/ssne_result.png")
    plt.show()

    visualize_similarity_distribution(P, Q, "Symmetric SNE", "/data/yutinghu/ML_HW7/ssne_similarity_hist.png")
    make_gif("/data/yutinghu/ML_HW7/gif_frames_ssne", "/data/yutinghu/ML_HW7/ssne_result.gif")
    '''
    perplexities = [5, 30, 50, 100]
    for perp in perplexities:
        print(f"\nRunning sSNE with perplexity = {perp}")
        Y, P, Q = ssne(X, 2, 50, perplexity=perp)

        # 2D clustering result
        plt.figure(figsize=(6, 6))
        plt.scatter(Y[:, 0], Y[:, 1], c=labels, cmap="tab10", s=10)
        plt.title(f"sSNE (perplexity = {perp})")
        plt.xticks([])
        plt.yticks([])
        plt.savefig(f"/data/yutinghu/ML_HW7/ssne_result_perp{perp}.png")
        plt.close()

        # Pairwise similarity distribution
        visualize_similarity_distribution(
            P, Q,
            title_prefix=f"sSNE (perplexity = {perp})",
            save_path=f"/data/yutinghu/ML_HW7/ssne_similarity_hist_perp{perp}.png"
        )