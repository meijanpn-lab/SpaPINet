from __future__ import division
from __future__ import print_function

import torch

from utils_SpaPINet import features_construct_graph, spatial_construct_graph1, spatial_construct_graph, \
    spatial_construct_graph_knn
import os
import argparse
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
# import squidpy as sq

from config import Config


def mk_dir(input_path):
    if not os.path.exists(input_path):
        os.makedirs(input_path)
    return input_path


def normalize1(adata, highly_genes=3000):
    print("start select HVGs")
    sc.pp.filter_genes(adata, min_cells=5)
    # Normalization
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
    adata = adata[:, adata.var['highly_variable']].copy()
    adata.obsm['raw'] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    # sc.pp.log1p(adata)
    sc.pp.scale(adata, zero_center=False, max_value=10)
    # adata.X=adata.X.toarray()
    return adata


def normalize2(adata, highly_genes=3000):
    print("start select HVGs")
    sc.pp.filter_genes(adata, min_cells=5)
    adata.obsm['raw'] = adata.X.copy()

    sc.pp.normalize_total(adata, target_sum=1e4)
    # sc.pp.log1p(adata)
    sc.pp.scale(adata, zero_center=False, max_value=10)
    # adata.X=adata.X.toarray()
    return adata


def load_ST_file(dataset, highly_genes, k, k1, radius, data_path, sq=None):
    if dataset.startswith('15'):  # DLPFC dataset
        print("load DLPFC dataset:")
        file_fold = f"{data_path}/"

        # 读取原始数据
        raw = sc.read_visium(path=file_fold, count_file='filtered_feature_bc_matrix.h5')

        # 读取空间坐标
        spatial = pd.read_csv(file_fold + "spatial/tissue_positions_list.csv",
                              sep=",",
                              header=None,
                              na_filter=False,
                              index_col=0,
                              )
        spatial.columns = ["X0", "X1", "X2", "X3", "X4"]
        raw.obs["x_array"] = spatial.loc[raw.obs_names, "X1"]
        raw.obs["y_array"] = spatial.loc[raw.obs_names, "X2"]
        raw.obs["x_pixel"] = spatial.loc[raw.obs_names, "X3"]
        raw.obs["y_pixel"] = spatial.loc[raw.obs_names, "X4"]

        # 读取标签数据
        Ann_df = pd.read_csv(f'{data_path}/metadata.tsv', sep='\t')
        Ann_df['Ground Truth'] = Ann_df['layer_guess']

        # 将标签添加到adata中
        raw.obs['ground_truth'] = Ann_df.loc[raw.obs_names, 'Ground Truth']
        labels = raw.obs['ground_truth']
        ground = labels
        _, ground = np.unique(ground.astype(str), return_inverse=True)
        # raw.obs['ground_truth'] = labels.values
        raw.obs['ground'] = ground

        # ============ 新增：移除NA标签 ============
        print(f"移除NA标签前数据形状: {raw.shape}")

        # 找到NA标签的位置
        na_mask = raw.obs['ground_truth'].isnull()
        # na_indices = np.where(na_mask)[0]
        na_count = na_mask.sum()

        if na_count > 0:
            print(f"发现 {na_count} 个NA标签 ({na_count / len(raw) * 100:.1f}%)，正在移除...")

            # 获取有效样本的索引
            valid_indices = np.where(~na_mask)[0]

            # 创建新的AnnData对象，只包含有效样本
            raw_valid = raw[valid_indices, :].copy()

            # 确保所有必要的属性都被复制
            if 'x_array' in raw.obs.columns:
                raw_valid.obs['x_array'] = raw.obs['x_array'].iloc[valid_indices].values
                raw_valid.obs['y_array'] = raw.obs['y_array'].iloc[valid_indices].values
                raw_valid.obs['x_pixel'] = raw.obs['x_pixel'].iloc[valid_indices].values
                raw_valid.obs['y_pixel'] = raw.obs['y_pixel'].iloc[valid_indices].values

            # 更新空间坐标
            if 'spatial' in raw.obsm:
                raw_valid.obsm['spatial'] = raw.obsm['spatial'][valid_indices, :]

            raw = raw_valid
            print(f"移除NA标签后数据形状: {raw.shape}")
        else:
            print("未发现NA标签")
        # ============ NA标签移除完成 ============

        AA = raw.obs['ground_truth']
        _, AA_new = np.unique(np.array(AA, dtype=str), return_inverse=True)
        AA_new = torch.LongTensor(AA_new)
        n_clusters = len(AA_new.unique())

    elif dataset == "Breast_cancer":
        file_fold = data_path
        raw = sc.read_visium(file_fold, count_file='filtered_feature_bc_matrix.h5', load_images=True)
        raw.var_names_make_unique()

        df_meta = pd.read_table(file_fold + '/metadata.tsv', sep='\t', index_col=0)
        raw.obs['ground_truth'] = df_meta.loc[raw.obs_names, 'fine_annot_type'].values

        print("Breast_cancer的类别数", len(raw.obs['ground_truth'].unique()))

        spatial = pd.read_csv(file_fold + '/spatial/tissue_positions_list.csv',
                              sep=",",
                              header=None,
                              na_filter=False,
                              index_col=0,
                              )
        spatial.columns = ["X0", "X1", "X2", "X3", "X4"]
        raw.obs["x_array"] = spatial.loc[raw.obs_names, "X1"]
        raw.obs["y_array"] = spatial.loc[raw.obs_names, "X2"]
        raw.obs["x_pixel"] = spatial.loc[raw.obs_names, "X3"]
        raw.obs["y_pixel"] = spatial.loc[raw.obs_names, "X4"]

        labels = raw.obs['ground_truth']
        ground = labels
        _, ground = np.unique(ground.astype(str), return_inverse=True)
        # raw.obs['ground_truth'] = labels.values
        raw.obs['ground'] = ground

        # ============ 新增：移除NA标签 ============
        print(f"移除NA标签前数据形状: {raw.shape}")
        na_mask = raw.obs['ground_truth'].isnull()
        na_count = na_mask.sum()

        if na_count > 0:
            print(f"发现 {na_count} 个NA标签，正在移除...")
            valid_indices = np.where(~na_mask)[0]
            raw = raw[valid_indices, :].copy()
            print(f"移除NA标签后数据形状: {raw.shape}")
        else:
            print("未发现NA标签")
        # ============ NA标签移除完成 ============

        AA = raw.obs['ground_truth']
        _, AA_new = np.unique(np.array(AA, dtype=str), return_inverse=True)
        AA_new = torch.LongTensor(AA_new)
        n_clusters = len(AA_new.unique())

    elif dataset == "MBA":
        file_fold = data_path
        raw = sc.read_visium(file_fold, count_file='filtered_feature_bc_matrix.h5', load_images=True)
        raw.var_names_make_unique()

        df_meta = pd.read_table(file_fold + '/metadata.tsv', sep='\t', index_col=0)
        raw.obs['ground_truth'] = df_meta.loc[raw.obs_names, 'ground_truth'].values

        print("MBA的类别数", len(raw.obs['ground_truth'].unique()))

        spatial = pd.read_csv(file_fold + '/spatial/tissue_positions_list.csv',
                              sep=",",
                              header=None,
                              na_filter=False,
                              index_col=0,
                              )
        spatial.columns = ["X0", "X1", "X2", "X3", "X4"]
        raw.obs["x_array"] = spatial.loc[raw.obs_names, "X1"]
        raw.obs["y_array"] = spatial.loc[raw.obs_names, "X2"]
        raw.obs["x_pixel"] = spatial.loc[raw.obs_names, "X3"]
        raw.obs["y_pixel"] = spatial.loc[raw.obs_names, "X4"]

        labels = raw.obs['ground_truth']
        ground = labels
        _, ground = np.unique(ground.astype(str), return_inverse=True)
        # raw.obs['ground_truth'] = labels.values
        raw.obs['ground'] = ground

        # ============ 新增：移除NA标签 ============
        print(f"移除NA标签前数据形状: {raw.shape}")
        na_mask = raw.obs['ground_truth'].isnull()
        na_count = na_mask.sum()

        if na_count > 0:
            print(f"发现 {na_count} 个NA标签，正在移除...")
            valid_indices = np.where(~na_mask)[0]
            raw = raw[valid_indices, :].copy()
            print(f"移除NA标签后数据形状: {raw.shape}")
        else:
            print("未发现NA标签")
        # ============ NA标签移除完成 ============

        AA = raw.obs['ground_truth']
        _, AA_new = np.unique(np.array(AA, dtype=str), return_inverse=True)
        AA_new = torch.LongTensor(AA_new)
        n_clusters = len(AA_new.unique())

    elif dataset == "Mouse_brain":
        raw = sq.datasets.visium_hne_adata()
        raw.var_names_make_unique()
        raw.obs['ground_truth'] = raw.obs["cluster"]
        print(f"Mouse_brain数据大小：{raw.shape}，类别数：{len(raw.obs['ground_truth'].unique())}")

        x_array = raw.obs['array_row']
        y_array = raw.obs['array_col']
        raw.obs["x_array"] = x_array
        raw.obs["y_array"] = y_array

        labels = raw.obs['ground_truth']
        ground = labels
        _, ground = np.unique(ground.astype(str), return_inverse=True)
        # raw.obs['ground_truth'] = labels.values
        raw.obs['ground'] = ground

        # ============ 新增：移除NA标签 ============
        print(f"移除NA标签前数据形状: {raw.shape}")
        na_mask = raw.obs['ground_truth'].isnull()
        na_count = na_mask.sum()

        if na_count > 0:
            print(f"发现 {na_count} 个NA标签，正在移除...")
            valid_indices = np.where(~na_mask)[0]
            raw = raw[valid_indices, :].copy()
            print(f"移除NA标签后数据形状: {raw.shape}")
        else:
            print("未发现NA标签")
        # ============ NA标签移除完成 ============

        AA = raw.obs['ground_truth']
        _, AA_new = np.unique(np.array(AA, dtype=str), return_inverse=True)
        AA_new = torch.LongTensor(AA_new)
        n_clusters = len(AA_new.unique())

    elif dataset == "Adult_Mouse_Brain_Section_1":
        file_fold = data_path
        raw = sc.read_visium(file_fold, count_file='filtered_feature_bc_matrix.h5', load_images=True)
        print(raw)
        raw.var_names_make_unique()

        # df_meta = pd.read_table(file_fold + '/metadata.tsv', sep='\t', index_col=0)
        raw.obs['ground_truth'] = raw.obs["ground_truth"]

        print("Adult_Mouse_Brain_Section_1的类别数", len(raw.obs['ground_truth'].unique()))

        spatial = pd.read_csv(file_fold + '/spatial/tissue_positions_list.csv',
                              sep=",",
                              header=None,
                              na_filter=False,
                              index_col=0,
                              )
        spatial.columns = ["X0", "X1", "X2", "X3", "X4"]
        raw.obs["x_array"] = spatial.loc[raw.obs_names, "X1"]
        raw.obs["y_array"] = spatial.loc[raw.obs_names, "X2"]
        raw.obs["x_pixel"] = spatial.loc[raw.obs_names, "X3"]
        raw.obs["y_pixel"] = spatial.loc[raw.obs_names, "X4"]

        labels = raw.obs['ground_truth']
        ground = labels
        _, ground = np.unique(ground.astype(str), return_inverse=True)
        # raw.obs['ground_truth'] = labels.values
        raw.obs['ground'] = ground

        # ============ 新增：移除NA标签 ============
        print(f"移除NA标签前数据形状: {raw.shape}")
        na_mask = raw.obs['ground_truth'].isnull()
        na_count = na_mask.sum()

        if na_count > 0:
            print(f"发现 {na_count} 个NA标签，正在移除...")
            valid_indices = np.where(~na_mask)[0]
            raw = raw[valid_indices, :].copy()
            print(f"移除NA标签后数据形状: {raw.shape}")
        else:
            print("未发现NA标签")
        # ============ NA标签移除完成 ============

        AA = raw.obs['ground_truth']
        _, AA_new = np.unique(np.array(AA, dtype=str), return_inverse=True)
        AA_new = torch.LongTensor(AA_new)
        n_clusters = len(AA_new.unique())

    elif dataset == "PDAC":
        file_fold = data_path
        raw = sc.read(file_fold + "/PDAC_raw_428_19736.h5ad")
        raw.obs['ground_truth'] = raw.obs['Ground Truth']
        print("PDAC的类别数", raw.obs['ground_truth'].unique())

        x_array = raw.obs['x_array']
        y_array = raw.obs['y_array']

        labels = raw.obs['ground_truth']
        ground = labels
        _, ground = np.unique(ground.astype(str), return_inverse=True)
        # raw.obs['ground_truth'] = labels.values
        raw.obs['ground'] = ground

        # ============ 新增：移除NA标签 ============
        print(f"移除NA标签前数据形状: {raw.shape}")
        na_mask = raw.obs['ground_truth'].isnull()
        na_count = na_mask.sum()

        if na_count > 0:
            print(f"发现 {na_count} 个NA标签，正在移除...")
            valid_indices = np.where(~na_mask)[0]
            raw = raw[valid_indices, :].copy()
            print(f"移除NA标签后数据形状: {raw.shape}")
        else:
            print("未发现NA标签")
        # ============ NA标签移除完成 ============

        AA = raw.obs['ground_truth']
        _, AA_new = np.unique(np.array(AA, dtype=str), return_inverse=True)
        AA_new = torch.LongTensor(AA_new)
        n_clusters = len(AA_new.unique())

    elif dataset == 'Stereo':
        file_fold = data_path
        raw = sc.read(file_fold + '/Adult_stereo.h5ad')
        print(f"Stereo数据形状: {raw.shape}")
        raw.obs["ground_truth"] = raw.obs['Annotation']
        print("Stereo标签类别数：", len(raw.obs['Annotation'].unique()))

        image_coor = raw.obsm["spatial"]
        x_array = image_coor[:, 0]
        y_array = image_coor[:, 1]
        raw.obs["x_array"] = image_coor[:, 0]
        raw.obs["y_array"] = image_coor[:, 1]

        labels = raw.obs['ground_truth']
        ground = labels
        _, ground = np.unique(ground.astype(str), return_inverse=True)
        # raw.obs['ground_truth'] = labels.values
        raw.obs['ground'] = ground

        # ============ 新增：移除NA标签 ============
        print(f"移除NA标签前数据形状: {raw.shape}")
        na_mask = raw.obs['ground_truth'].isnull()
        na_count = na_mask.sum()

        if na_count > 0:
            print(f"发现 {na_count} 个NA标签，正在移除...")
            valid_indices = np.where(~na_mask)[0]
            raw = raw[valid_indices, :].copy()
            print(f"移除NA标签后数据形状: {raw.shape}")
        else:
            print("未发现NA标签")
        # ============ NA标签移除完成 ============

        AA = raw.obs['ground_truth']
        _, AA_new = np.unique(np.array(AA, dtype=str), return_inverse=True)
        AA_new = torch.LongTensor(AA_new)
        n_clusters = len(AA_new.unique())

    elif dataset == 'SeqFish':
        raw = sq.datasets.seqfish()
        raw.obs['ground_truth'] = raw.obs['celltype_mapped_refined']
        print("SeqFish标签类别数：", len(raw.obs['ground_truth'].unique()))

        # n_clusters = 22

        image_coor = raw.obsm["spatial"]
        x_array = image_coor[:, 0]
        y_array = image_coor[:, 1]
        raw.obs["x_array"] = image_coor[:, 0]
        raw.obs["y_array"] = image_coor[:, 1]

        labels = raw.obs['ground_truth']
        ground = labels
        _, ground = np.unique(ground.astype(str), return_inverse=True)
        # raw.obs['ground_truth'] = labels.values
        raw.obs['ground'] = ground

        # ============ 新增：移除NA标签 ============
        print(f"移除NA标签前数据形状: {raw.shape}")
        na_mask = raw.obs['ground_truth'].isnull()
        na_count = na_mask.sum()

        if na_count > 0:
            print(f"发现 {na_count} 个NA标签，正在移除...")
            valid_indices = np.where(~na_mask)[0]
            raw = raw[valid_indices, :].copy()
            print(f"移除NA标签后数据形状: {raw.shape}")
        else:
            print("未发现NA标签")
        # ============ NA标签移除完成 ============

        AA = raw.obs['ground_truth']
        _, AA_new = np.unique(np.array(AA, dtype=str), return_inverse=True)
        AA_new = torch.LongTensor(AA_new)
        n_clusters = len(AA_new.unique())

    elif dataset == "MVC":
        file_fold = data_path
        raw = sc.read_h5ad(file_fold + "STARmap_" + 'MVC' + '.h5ad')

        # n_clusters = 16
        image_coor = raw.obsm["spatial"]
        x_array = image_coor[:, 0]
        y_array = image_coor[:, 1]
        raw.obs["x_array"] = image_coor[:, 0]
        raw.obs["y_array"] = image_coor[:, 1]

        raw.var_names_make_unique()

        labels = raw.obs['layer_label'].copy()
        # add ground_truth
        ground = labels
        _, ground = np.unique(ground, return_inverse=True)
        raw.obs['ground_truth'] = labels.values
        raw.obs['ground'] = ground

        # ============ 新增：移除NA标签 ============
        print(f"移除NA标签前数据形状: {raw.shape}")
        na_mask = raw.obs['ground_truth'].isnull()
        na_count = na_mask.sum()

        if na_count > 0:
            print(f"发现 {na_count} 个NA标签，正在移除...")
            valid_indices = np.where(~na_mask)[0]
            raw = raw[valid_indices, :].copy()
            print(f"移除NA标签后数据形状: {raw.shape}")
        else:
            print("未发现NA标签")
        # ============ NA标签移除完成 ============

        AA = raw.obs['ground_truth']
        _, AA_new = np.unique(np.array(AA, dtype=str), return_inverse=True)
        AA_new = torch.LongTensor(AA_new)
        n_clusters = len(AA_new.unique())

    elif dataset in ['E1S1', 'E2S1', 'E2S2', 'E2S3', 'E2S4']:
        raw = sc.read_h5ad(input)
        # n_clusters = 16
        image_coor = raw.obsm["spatial"]
        x_array = image_coor[:, 0]
        y_array = image_coor[:, 1]
        raw.obs["x_array"] = image_coor[:, 0]
        raw.obs["y_array"] = image_coor[:, 1]

        raw.var_names_make_unique()

        labels = raw.obs['annotation'].copy()
        # add ground_truth
        ground = labels
        _, ground = np.unique(ground.astype(str), return_inverse=True)
        raw.obs['ground_truth'] = labels.values
        raw.obs['ground'] = ground

        # ============ 新增：移除NA标签 ============
        print(f"移除NA标签前数据形状: {raw.shape}")
        na_mask = raw.obs['ground_truth'].isnull()
        na_count = na_mask.sum()

        if na_count > 0:
            print(f"发现 {na_count} 个NA标签，正在移除...")
            valid_indices = np.where(~na_mask)[0]
            raw = raw[valid_indices, :].copy()
            print(f"移除NA标签后数据形状: {raw.shape}")
        else:
            print("未发现NA标签")
        # ============ NA标签移除完成 ============

        AA = raw.obs['ground_truth']
        _, AA_new = np.unique(np.array(AA, dtype=str), return_inverse=True)
        AA_new = torch.LongTensor(AA_new)
        n_clusters = len(AA_new.unique())

    elif dataset == "MSC":
        file_fold = data_path
        raw = sc.read_h5ad(file_fold + "osmFISH_" + 'MSC' + '.h5ad')

        # n_clusters = 16
        image_coor = raw.obsm["spatial"]
        x_array = image_coor[:, 0]
        y_array = image_coor[:, 1]
        raw.obs["x_array"] = image_coor[:, 0]
        raw.obs["y_array"] = image_coor[:, 1]

        raw.var_names_make_unique()

        labels = raw.obs['Region'].copy()
        # add ground_truth
        ground = labels
        _, ground = np.unique(ground, return_inverse=True)
        raw.obs['ground_truth'] = labels.values
        raw.obs['ground'] = ground

        # ============ 新增：移除NA标签 ============
        print(f"移除NA标签前数据形状: {raw.shape}")
        na_mask = raw.obs['ground_truth'].isnull()
        na_count = na_mask.sum()

        if na_count > 0:
            print(f"发现 {na_count} 个NA标签，正在移除...")
            valid_indices = np.where(~na_mask)[0]
            raw = raw[valid_indices, :].copy()
            print(f"移除NA标签后数据形状: {raw.shape}")
        else:
            print("未发现NA标签")
        # ============ NA标签移除完成 ============

        AA = raw.obs['ground_truth']
        _, AA_new = np.unique(np.array(AA, dtype=str), return_inverse=True)
        AA_new = torch.LongTensor(AA_new)
        n_clusters = len(AA_new.unique())

    else:
        raise ValueError(f"未知的数据集: {dataset}")

    # 最终验证：确保没有NA标签
    if 'ground_truth' in raw.obs.columns:
        remaining_na = raw.obs['ground_truth'].isnull().sum()
        if remaining_na > 0:
            print(f"警告：处理后仍有 {remaining_na} 个NA标签")
        else:
            print("确认：所有NA标签已成功移除")

    adata = raw
    adata.var_names_make_unique()
    # adata.obs['ground'] = labels
    # adata.obs['ground_truth'] = labels
    # adata.var_names_make_unique()
    if dataset.startswith('15') or dataset in ['Human_Breast_Cancer', 'Mouse_Brain_Anterior', 'E1S1', 'E2S1', 'E2S2',
                                               'E2S3', 'E2S4']:
        adata = normalize1(adata, highly_genes=highly_genes)
    else:
        adata = normalize2(adata, highly_genes=highly_genes)
    fadj = features_construct_graph(adata.X, k=k)  # K=15
    # sadj, graph_nei, graph_neg = spatial_construct_graph1(adata, radius=radius)
    # sadj, graph_nei, graph_neg = spatial_construct_graph(adata.obsm['spatial'], k=k)
    sadj, graph_nei, graph_neg = spatial_construct_graph_knn(adata.obsm['spatial'], k=k1)
    hadj = fadj + sadj
    hadj.data = (hadj.data > 0).astype(np.int32)
    adata.obsm["fadj"] = fadj
    adata.obsm["sadj"] = sadj
    adata.obsm["hadj"] = hadj
    adata.var_names_make_unique()
    return adata


if __name__ == "__main__":
    parse = argparse.ArgumentParser()
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    Dataset_test = ['MSC']

    for dataset in Dataset_test:
        if dataset.startswith('15'):
            savepath = "../generate_data/DLPFC/" + dataset + "/"
            input = f'../data/DLPFC/{dataset}/'
            config_file = './config/' + 'DLPFC_SpaPINet' + '.ini'

        elif dataset in ['E1S1', 'E2S1', 'E2S2', 'E2S3', 'E2S4']:
            savepath = "../generate_data/Embryo/" + dataset + "/"
            input = "../data/Embryo/" + "E9.5_" + dataset + '.h5ad'
            config_file = './config/' + 'Embryo' + '.ini'

        else:
            savepath = "../generate_data/" + dataset + "/"
            input = f'../data/{dataset}/'
            config_file = './config/' + dataset + '_SpaPINet.ini'

        mk_dir(savepath)
        config = Config(config_file)
        adata = load_ST_file(dataset, config.fdim, config.k, config.k1, config.radius, input)
        print("saving", adata.shape)

        adata.write(f'{savepath}SpaPINet.h5ad')
        print("done!")
