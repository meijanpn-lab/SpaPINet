import os
from pathlib import Path
from scipy.sparse import issparse
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from utils_SpaPINet import *
from models1 import SpaPINet


def infer_clustering(model, features, sadj, fadj, n_clusters, seed, n_init):
    model.eval()
    with torch.no_grad():
        _, _, emb, _, _, _, _, _, mean = model(features, sadj, fadj)
    emb = np.nan_to_num(emb.detach().cpu().numpy(), nan=0.0)
    mean = np.nan_to_num(mean.detach().cpu().numpy(), nan=0.0)
    idx = KMeans(n_clusters=n_clusters, random_state=seed, n_init=n_init).fit_predict(emb)
    return emb, mean, idx


def clustering_scores(labels, idx):
    valid = np.asarray(pd.notna(labels))
    return (
        adjusted_rand_score(np.asarray(labels)[valid], idx[valid]),
        normalized_mutual_info_score(np.asarray(labels)[valid], idx[valid])
    )


def fix_seed(seed):
    import random
    import torch
    from torch.backends import cudnn
    # 种子为366
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


def load_data(dataset):
    # fix_seed(366)
    if dataset.startswith('15'):
        path = "../generate_data/DLPFC/" + dataset + "/"

    elif dataset in ['E1S1']:
        path = "../generate_data/Embryo/" + dataset + "/"
    else:
        path = "../generate_data/" + dataset + "/"

    adata = sc.read_h5ad(f'{path}SpaPINet.h5ad')
    adata.X = adata.X.toarray() if issparse(adata.X) else adata.X
    features = torch.FloatTensor(adata.X)
    if dataset in ['MVC', 'MSC']:
        # adata.obs['ground_truth'] = adata.obs['cluster']
        adata.obs['array_row'] = adata.obsm['spatial'][:, 0]
        adata.obs['array_col'] = adata.obsm['spatial'][:, 1]
    if dataset == 'E1S1':
        adata.obs['ground_truth'] = adata.obs['annotation']
        adata.obs['array_row'] = adata.obsm['spatial'][:, 0]
        adata.obs['array_col'] = adata.obsm['spatial'][:, 1]
    labels = adata.obs['ground']
    fadj = adata.obsm['fadj']
    sadj = adata.obsm['sadj']
    hadj = adata.obsm['hadj']
    nfadj = normalize_sparse_matrix(fadj + sp.eye(fadj.shape[0]))
    nfadj = sparse_mx_to_torch_sparse_tensor(nfadj)
    nsadj = normalize_sparse_matrix(sadj + sp.eye(sadj.shape[0]))  # 空间图构造时已经包含自连接（目前已经去除）
    nsadj = sparse_mx_to_torch_sparse_tensor(nsadj)

    fadj = sparse_mx_to_torch_sparse_tensor(fadj)
    sadj = sparse_mx_to_torch_sparse_tensor(sadj)
    hadj = sparse_mx_to_torch_sparse_tensor(hadj)

    print("done")
    return adata, features, labels, sadj, fadj, hadj, nfadj, nsadj


def main():
    os.chdir(Path(__file__).resolve().parent)
    outdir = Path('result/MSC')
    weight_path = outdir / 'weight_MSC.pth'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    weights = torch.load(weight_path, map_location='cpu', weights_only=True)
    fix_seed(weights['seed'])
    torch.use_deterministic_algorithms(True, warn_only=True)

    adata, features, labels, _, _, _, fadj, sadj = load_data('MSC')
    if adata.obs_names.tolist() != weights['obs_names'] or adata.var_names.tolist() != weights['var_names']:
        raise ValueError('The spot or gene order differs from the model weights.')

    model = SpaPINet(**weights['model_kwargs']).to(device)
    model.load_state_dict(weights['model_state_dict'])

    _, _, idx = infer_clustering(
        model, features.to(device), sadj.to(device), fadj.to(device),
        weights['model_kwargs']['class_num'], weights['seed'], weights['n_init']
    )
    ari, nmi = clustering_scores(labels, idx)

    adata.obs['idx_load'] = pd.Categorical(idx.astype(str))
    title = f'SpaPINet\nARI={ari:.2f}, NMI={nmi:.2f}'
    ax = sc.pl.embedding(adata, basis='spatial', color='idx_load', title=title, show=False)
    ax.invert_yaxis()
    ax.set_aspect('equal')
    plt.savefig(outdir / 'load_clustering_spatial.jpg', bbox_inches='tight', dpi=600)
    plt.close('all')

    pd.DataFrame({'spot': adata.obs_names, 'cluster': idx}).to_csv(
        outdir / 'load_clustering_labels.csv', index=False
    )
    pd.DataFrame([{'dataset': 'MSC', 'ari': ari, 'nmi': nmi}]).to_csv(
        outdir / 'load_clustering_results.csv', index=False
    )
    print(f'MSC: ARI={ari:.4f}, NMI={nmi:.4f}')


if __name__ == '__main__':
    main()
