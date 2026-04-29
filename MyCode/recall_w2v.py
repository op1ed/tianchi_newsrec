import argparse
import os
import pickle
import random
import signal
import warnings
from collections import defaultdict
from random import shuffle

import multitasking
import numpy as np
import pandas as pd
from annoy import AnnoyIndex
from gensim.models import Word2Vec
from tqdm import tqdm

from utils import Logger, evaluate

warnings.filterwarnings('ignore')

max_threads = multitasking.config['CPU_CORES']
multitasking.set_max_threads(max_threads)
multitasking.set_engine('process')
signal.signal(signal.SIGINT, multitasking.killall)

seed = 2020
random.seed(seed)
np.random.seed(seed)


def parse_args():
    parser = argparse.ArgumentParser(description='w2v 召回')
    parser.add_argument(
        '--mode',
        choices=['valid', 'online'],
        default='valid',
        help='valid: 线下验证；online: 线上召回',
    )
    parser.add_argument(
        '--logfile',
        default='test.log',
        help='日志文件名',
    )
    parser.add_argument(
        '--recent_k',
        type=int,
        default=1,
        help='recall 时使用用户最近多少次点击行为',
    )
    parser.add_argument(
        '--annoy_topk',
        type=int,
        default=100,
        help='近邻检索返回多少个候选',
    )
    parser.add_argument(
        '--recall_num',
        type=int,
        default=50,
        help='每个用户最终保留多少个召回结果',
    )
    parser.add_argument(
        '--annoy_n_trees',
        type=int,
        default=100,
        help='Annoy 建树数量',
    )
    parser.add_argument(
        '--vector_size',
        type=int,
        default=16,
        help='Embedding 维度',
    )
    parser.add_argument(
        '--retrieve_method',
        choices=['annoy', 'hnsw', 'bruteforce'],
        default='annoy',
        help='近邻检索方式：annoy / hnsw / bruteforce',
    )
    parser.add_argument(
        '--hnsw_m',
        type=int,
        default=16,
        help='HNSW 图的最大邻居数',
    )
    parser.add_argument(
        '--hnsw_ef_construction',
        type=int,
        default=200,
        help='HNSW 建图时 ef_construction',
    )
    parser.add_argument(
        '--hnsw_ef_search',
        type=int,
        default=100,
        help='HNSW 检索时 ef_search',
    )
    return parser.parse_args()


args = parse_args()

mode = args.mode
logfile = args.logfile

# 初始化日志
os.makedirs('../user_data/log', exist_ok=True)
log = Logger(f'../user_data/log/{logfile}').logger
log.info(
    f'w2v 召回，mode: {mode}, recent_k: {args.recent_k}, '
    f'retrieve_method: {args.retrieve_method}, topk: {args.annoy_topk}, '
    f'recall_num: {args.recall_num}, annoy_n_trees: {args.annoy_n_trees}, '
    f'hnsw_m: {args.hnsw_m}, hnsw_ef_construction: {args.hnsw_ef_construction}, '
    f'hnsw_ef_search: {args.hnsw_ef_search}, '
    f'vector_size: {args.vector_size}'
)


def word2vec(df_, f1, f2, model_path, vector_size):
    """
    训练嵌入模型
    """
    df = df_.copy()

    tmp = (
        df.groupby(f1)[f2]
        .agg(list)
        .reset_index(name=f'{f1}_{f2}_list')
    )

    sentences = tmp[f'{f1}_{f2}_list'].values.tolist()

    words = []
    for i in range(len(sentences)):
        # 转化成str数组才能进行word2vec训练
        x = [str(x) for x in sentences[i]]
        sentences[i] = x
        words.extend(x)

    os.makedirs(model_path, exist_ok=True)
    model_file = os.path.join(model_path, f'w2v_{vector_size}.m')

    if os.path.exists(model_file):
        model = Word2Vec.load(model_file)
    else:
        model = Word2Vec(
            sentences=sentences,
            vector_size=vector_size,
            window=2,
            min_count=1,
            sg=1,
            hs=0,
            seed=seed,
            negative=5,
            workers=10,
            epochs=20,
        )
        model.save(model_file)

    article_vec_map = {}
    for word in set(words):
        if word in model.wv:
            article_vec_map[int(word)] = model.wv[word]

    return article_vec_map


def build_retrieval_index(article_vec_map, vector_size, args):
    """
    构建近邻检索索引
    """
    method = args.retrieve_method

    article_ids = list(article_vec_map.keys())
    emb_matrix = np.array(
        [article_vec_map[article_id] for article_id in article_ids],
        dtype=np.float32,
    )

    if method == 'annoy':
        article_index = AnnoyIndex(vector_size, 'angular')
        article_index.set_seed(seed)

        for article_id, emb in tqdm(article_vec_map.items()):
            article_index.add_item(article_id, emb)

        article_index.build(args.annoy_n_trees)

        index_meta = {
            'method': 'annoy',
            'index': article_index,
        }
        return index_meta

    if method == 'hnsw':
        import hnswlib
        
        # hnswlib 的 label 使用连续整数
        item_to_idx = {article_id: idx for idx, article_id in enumerate(article_ids)}
        idx_to_item = {idx: article_id for article_id, idx in item_to_idx.items()}

        hnsw_index = hnswlib.Index(space='cosine', dim=vector_size)
        # 初始化参数,M:每个节点最多连多少条边
        hnsw_index.init_index(
            max_elements=len(article_ids),
            ef_construction=args.hnsw_ef_construction,
            M=args.hnsw_m,
            random_seed=seed,
        )
        hnsw_index.add_items(
            emb_matrix,
            ids=np.arange(len(article_ids)),
        )
        hnsw_index.set_ef(args.hnsw_ef_search)

        index_meta = {
            'method': 'hnsw',
            'index': hnsw_index,
            'item_to_idx': item_to_idx,
            'idx_to_item': idx_to_item,
        }
        return index_meta

    if method == 'bruteforce':
        # 归一化后用点积等价于 cosine similarity
        norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-12, None)
        emb_matrix = emb_matrix / norms

        index_meta = {
            'method': 'bruteforce',
            'emb_matrix': emb_matrix,
            'article_ids': np.array(article_ids),
        }
        return index_meta

    raise ValueError(f'不支持的 retrieve_method: {method}')


def search_similar_items(index_meta, query_vec, topk):
    """
    根据不同检索方式查询近邻
    返回：
        item_ids: list[int]
        sim_scores: list[float]
    """
    method = index_meta['method']

    if method == 'annoy':
        item_ids, distances = index_meta['index'].get_nns_by_vector(
            query_vec,
            topk,
            include_distances=True,
        )
        sim_scores = [2 - distance for distance in distances]
        return item_ids, sim_scores

    if method == 'hnsw':
        query_vec = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        labels, distances = index_meta['index'].knn_query(query_vec, k=topk)

        labels = labels[0].tolist()
        distances = distances[0].tolist()

        item_ids = [index_meta['idx_to_item'][idx] for idx in labels]
        # hnswlib cosine 距离 = 1 - cosine_similarity
        sim_scores = [1 - dist for dist in distances]
        return item_ids, sim_scores

    if method == 'bruteforce':
        query_vec = np.asarray(query_vec, dtype=np.float32)
        norm = np.linalg.norm(query_vec)
        if norm < 1e-12:
            return [], []

        query_vec = query_vec / norm
        sims = np.dot(index_meta['emb_matrix'], query_vec)

        topk = min(topk, len(sims))
        top_indices = np.argpartition(-sims, topk - 1)[:topk]
        top_indices = top_indices[np.argsort(-sims[top_indices])]

        item_ids = index_meta['article_ids'][top_indices].tolist()
        sim_scores = sims[top_indices].tolist()
        return item_ids, sim_scores

    raise ValueError(f'不支持的 retrieve_method: {method}')


@multitasking.task
def recall(
    df_query,
    article_vec_map,
    index_meta,
    user_item_dict,
    worker_id,
    recent_k,
    retrieve_topk,
    recall_num,
):
    data_list = []

    for user_id, item_id in tqdm(df_query.values):
        rank = defaultdict(float)

        if user_id not in user_item_dict:
            continue

        interacted_items = user_item_dict[user_id]
        interacted_items = interacted_items[-recent_k:]

        for item in interacted_items:
            if item not in article_vec_map:
                continue

            article_vec = article_vec_map[item]

            item_ids, sim_scores = search_similar_items(
                index_meta,
                article_vec,
                retrieve_topk,
            )

            for relate_item, wij in zip(item_ids, sim_scores):
                if relate_item not in interacted_items:
                    rank[relate_item] += wij

        sim_items = sorted(
            rank.items(),
            key=lambda d: d[1],
            reverse=True,
        )[:recall_num]

        item_ids = [item[0] for item in sim_items]
        item_sim_scores = [item[1] for item in sim_items]

        df_temp = pd.DataFrame()
        df_temp['article_id'] = item_ids
        df_temp['sim_score'] = item_sim_scores
        df_temp['user_id'] = user_id

        if item_id == -1:
            df_temp['label'] = np.nan
        else:
            df_temp['label'] = 0
            df_temp.loc[df_temp['article_id'] == item_id, 'label'] = 1

        df_temp = df_temp[['user_id', 'article_id', 'sim_score', 'label']]
        df_temp['user_id'] = df_temp['user_id'].astype(int)
        df_temp['article_id'] = df_temp['article_id'].astype(int)

        data_list.append(df_temp)

    if data_list:
        df_data = pd.concat(data_list, sort=False, ignore_index=True)
    else:
        df_data = pd.DataFrame(
            columns=['user_id', 'article_id', 'sim_score', 'label']
        )

    os.makedirs('../user_data/tmp/w2v', exist_ok=True)
    df_data.to_pickle(f'../user_data/tmp/w2v/{worker_id}.pkl')


if __name__ == '__main__':
    if mode == 'valid':
        df_click = pd.read_pickle('../user_data/data/offline/click.pkl')
        df_query = pd.read_pickle('../user_data/data/offline/query.pkl')

        os.makedirs('../user_data/model/offline', exist_ok=True)

        w2v_file = '../user_data/data/offline/article_w2v.pkl'
        model_path = '../user_data/model/offline'
    else:
        df_click = pd.read_pickle('../user_data/data/online/click.pkl')
        df_query = pd.read_pickle('../user_data/data/online/query.pkl')

        os.makedirs('../user_data/model/online', exist_ok=True)

        w2v_file = '../user_data/data/online/article_w2v.pkl'
        model_path = '../user_data/model/online'

    log.debug(f'df_click shape: {df_click.shape}')
    log.debug(f'{df_click.head()}')

    article_vec_map = word2vec(
        df_click,
        'user_id',
        'click_article_id',
        model_path,
        vector_size=args.vector_size,
    )

    with open(w2v_file, 'wb') as f:
        pickle.dump(article_vec_map, f)

    # 构建检索索引
    log.info(f'开始构建索引，retrieve_method={args.retrieve_method}')
    index_meta = build_retrieval_index(
        article_vec_map,
        args.vector_size,
        args,
    )

    user_item_ = df_click.groupby('user_id')['click_article_id'].agg(
        lambda x: list(x)
    ).reset_index()
    user_item_dict = dict(
        zip(user_item_['user_id'], user_item_['click_article_id'])
    )

    # 召回
    n_split = max_threads
    all_users = df_query['user_id'].unique()
    shuffle(all_users)
    total = len(all_users)
    n_len = max(1, total // n_split)

    os.makedirs('../user_data/tmp/w2v', exist_ok=True)

    # 清空临时文件夹
    for path, _, file_list in os.walk('../user_data/tmp/w2v'):
        for file_name in file_list:
            os.remove(os.path.join(path, file_name))

    for i in range(0, total, n_len):
        part_users = all_users[i:i + n_len]
        df_temp = df_query[df_query['user_id'].isin(part_users)]
        recall(
            df_temp,
            article_vec_map,
            index_meta,
            user_item_dict,
            i,
            args.recent_k,
            args.annoy_topk,
            args.recall_num,
        )

    multitasking.wait_for_tasks()
    log.info('合并任务')

    df_list = []
    for path, _, file_list in os.walk('../user_data/tmp/w2v'):
        for file_name in file_list:
            df_temp = pd.read_pickle(os.path.join(path, file_name))
            if not df_temp.empty:
                df_list.append(df_temp)

    if df_list:
        df_data = pd.concat(df_list, ignore_index=True, sort=False)
    else:
        df_data = pd.DataFrame(
            columns=['user_id', 'article_id', 'sim_score', 'label']
        )

    df_data = df_data.sort_values(
        ['user_id', 'sim_score'],
        ascending=[True, False]
    ).reset_index(drop=True)
    log.debug(f'df_data.head: {df_data.head()}')

    if mode == 'valid':
        log.info('计算召回指标')

        total = df_query[df_query['click_article_id'] != -1].user_id.nunique()

        hitrate_5, mrr_5, hitrate_10, mrr_10, hitrate_20, mrr_20, hitrate_40, mrr_40, hitrate_50, mrr_50 = evaluate(
            df_data[df_data['label'].notnull()],
            total,
        )

        log.debug(
            "\nw2v metrics: \n"
            f"hitrate@5={hitrate_5:.6f}, mrr@5={mrr_5:.6f}, \n"
            f"hitrate@10={hitrate_10:.6f}, mrr@10={mrr_10:.6f}, \n"
            f"hitrate@20={hitrate_20:.6f}, mrr@20={mrr_20:.6f}, \n"
            f"hitrate@40={hitrate_40:.6f}, mrr@40={mrr_40:.6f}, \n"
            f"hitrate@50={hitrate_50:.6f}, mrr@50={mrr_50:.6f}\n"
        )

    if mode == 'valid':
        df_data.to_pickle('../user_data/data/offline/recall_w2v.pkl')
    else:
        df_data.to_pickle('../user_data/data/online/recall_w2v.pkl')