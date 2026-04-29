from __future__ import annotations

import argparse
import heapq
import random
from collections import defaultdict
from pathlib import Path
from random import shuffle

import multitasking
import numpy as np
import pandas as pd
from tqdm import tqdm

from utils import Logger, evaluate

"""

"""


max_threads = multitasking.config["CPU_CORES"]
multitasking.set_max_threads(max_threads)
multitasking.set_engine("process")

random.seed(2020)
np.random.seed(2020)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="implicit mf 召回：BPR-MF")
    parser.add_argument(
        "--mode",
        choices=["valid", "online"],
        default="valid",
        help="valid: 线下验证；online: 线上召回",
    )
    parser.add_argument("--logfile", default="test.log", help="日志文件名")
    parser.add_argument("--factors", type=int, default=64, help="隐向量维度")
    parser.add_argument("--epochs", type=int, default=5, help="训练轮数")
    parser.add_argument("--lr", type=float, default=0.03, help="学习率")
    parser.add_argument("--reg", type=float, default=0.01, help="L2 正则")
    parser.add_argument("--neg_num", type=int, default=3, help="每个正样本采几个负样本")
    parser.add_argument("--recall_num", type=int, default=100, help="每个用户最终保留多少个召回结果")
    return parser.parse_args()


def build_logger(log_dir: Path, logfile: str):
    log_dir.mkdir(parents=True, exist_ok=True)
    return Logger(str(log_dir / logfile)).logger


def get_mode_paths(base_dir: Path, mode: str) -> tuple[Path, Path, Path]:
    if mode == "valid":
        data_dir = base_dir / "user_data" / "data" / "offline"
        emb_dir = base_dir / "user_data" / "emb" / "offline"
    else:
        data_dir = base_dir / "user_data" / "data" / "online"
        emb_dir = base_dir / "user_data" / "emb" / "online"

    emb_dir.mkdir(parents=True, exist_ok=True)
    click_path = data_dir / "click.pkl"
    query_path = data_dir / "query.pkl"
    emb_path = emb_dir / "implicit_mf_emb.npz"
    return click_path, query_path, emb_path


def build_train_data(df_click: pd.DataFrame):
    user_ids = sorted(df_click["user_id"].unique().tolist())
    item_ids = sorted(df_click["click_article_id"].unique().tolist())

    user2idx = {user_id: idx for idx, user_id in enumerate(user_ids)}
    item2idx = {item_id: idx for idx, item_id in enumerate(item_ids)}
    idx2item = np.array(item_ids)

    user_pos = defaultdict(set)
    train_pairs = []

    for user_id, item_id in df_click[["user_id", "click_article_id"]].values:
        u = user2idx[user_id]
        i = item2idx[item_id]
        user_pos[u].add(i)
        train_pairs.append((u, i))

    return user2idx, item2idx, idx2item, user_pos, train_pairs


def sample_negative(user_pos_set: set[int], n_items: int) -> int:
    while True:
        j = random.randint(0, n_items - 1)
        if j not in user_pos_set:
            return j


def train_bpr_mf(
    train_pairs: list[tuple[int, int]],
    user_pos: dict[int, set[int]],
    n_users: int,
    n_items: int,
    factors: int,
    epochs: int,
    lr: float,
    reg: float,
    neg_num: int,
):
    user_emb = np.random.normal(0, 0.01, size=(n_users, factors)).astype(np.float32)
    item_emb = np.random.normal(0, 0.01, size=(n_items, factors)).astype(np.float32)
    item_bias = np.zeros(n_items, dtype=np.float32)

    for epoch in range(epochs):
        random.shuffle(train_pairs)
        total_loss = 0.0

        for u, i in tqdm(train_pairs, desc=f"train-bpr-epoch-{epoch + 1}"):
            for _ in range(neg_num):
                j = sample_negative(user_pos[u], n_items)

                pu = user_emb[u].copy()
                qi = item_emb[i].copy()
                qj = item_emb[j].copy()

                x = float(np.dot(pu, qi - qj) + item_bias[i] - item_bias[j])
                # sigmoid(-x)，写成稳定形式
                grad = 1.0 / (1.0 + np.exp(x))

                user_emb[u] += lr * (grad * (qi - qj) - reg * pu)
                item_emb[i] += lr * (grad * pu - reg * qi)
                item_emb[j] += lr * (-grad * pu - reg * qj)
                item_bias[i] += lr * (grad - reg * item_bias[i])
                item_bias[j] += lr * (-grad - reg * item_bias[j])

                total_loss += -np.log(1.0 / (1.0 + np.exp(-x)) + 1e-12)

        print(f"epoch={epoch + 1}, bpr_loss={total_loss:.4f}")

    return user_emb, item_emb, item_bias


def clear_dir(dir_path: Path) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    for file_path in dir_path.iterdir():
        if file_path.is_file():
            file_path.unlink()


@multitasking.task
def recall(
    df_query_part: pd.DataFrame,
    user2idx: dict,
    idx2item: np.ndarray,
    user_pos: dict[int, set[int]],
    user_emb: np.ndarray,
    item_emb: np.ndarray,
    item_bias: np.ndarray,
    worker_id: int,
    tmp_dir: Path,
    recall_num: int,
):
    data_list = []
    n_items = len(idx2item)

    for user_id, item_id in tqdm(df_query_part.values, desc=f"recall-{worker_id}"):
        if user_id not in user2idx:
            continue

        u = user2idx[user_id]
        scores = user_emb[u] @ item_emb.T + item_bias

        # 过滤用户历史已点击新闻
        for hist_i in user_pos.get(u, set()):
            scores[hist_i] = -np.inf

        topn = min(recall_num, n_items)
        candidate_idx = np.argpartition(-scores, topn - 1)[:topn]
        candidate_idx = candidate_idx[np.argsort(-scores[candidate_idx])]

        article_ids = idx2item[candidate_idx]
        sim_scores = scores[candidate_idx]

        df_temp = pd.DataFrame(
            {
                "user_id": user_id,
                "article_id": article_ids,
                "sim_score": sim_scores,
            }
        )

        if item_id == -1:
            df_temp["label"] = np.nan
        else:
            df_temp["label"] = 0
            df_temp.loc[df_temp["article_id"] == item_id, "label"] = 1

        df_temp = df_temp[["user_id", "article_id", "sim_score", "label"]]
        df_temp["user_id"] = df_temp["user_id"].astype(int)
        df_temp["article_id"] = df_temp["article_id"].astype(int)
        data_list.append(df_temp)

    if data_list:
        df_data = pd.concat(data_list, ignore_index=True, sort=False)
    else:
        df_data = pd.DataFrame(columns=["user_id", "article_id", "sim_score", "label"])

    tmp_dir.mkdir(parents=True, exist_ok=True)
    df_data.to_pickle(tmp_dir / f"{worker_id}.pkl")


def merge_recall_results(tmp_dir: Path) -> pd.DataFrame:
    df_list = []
    for file_path in sorted(tmp_dir.glob("*.pkl")):
        df_tmp = pd.read_pickle(file_path)
        if not df_tmp.empty:
            df_list.append(df_tmp)

    if not df_list:
        return pd.DataFrame(columns=["user_id", "article_id", "sim_score", "label"])

    df_data = pd.concat(df_list, ignore_index=True, sort=False)
    df_data = df_data.sort_values(
        ["user_id", "sim_score"], ascending=[True, False]
    ).reset_index(drop=True)
    return df_data


def main() -> None:
    args = parse_args()

    base_dir = Path("..")
    log = build_logger(base_dir / "user_data" / "log", args.logfile)
    log.info(
        f"implicit mf 召回，mode: {args.mode}, factors: {args.factors}, "
        f"epochs: {args.epochs}, lr: {args.lr}, reg: {args.reg}, "
        f"neg_num: {args.neg_num}, recall_num: {args.recall_num}"
    )

    click_path, query_path, emb_path = get_mode_paths(base_dir, args.mode)
    tmp_dir = base_dir / "user_data" / "tmp" / "implicit_mf"

    df_click = pd.read_pickle(click_path)
    df_query = pd.read_pickle(query_path)

    log.debug(f"df_click shape: {df_click.shape}")
    log.debug(f"df_query shape: {df_query.shape}")
    log.debug(f"df_click.head():\n{df_click.head()}")

    user2idx, item2idx, idx2item, user_pos, train_pairs = build_train_data(df_click)
    log.info(f"n_users={len(user2idx)}, n_items={len(item2idx)}, train_pairs={len(train_pairs)}")

    user_emb, item_emb, item_bias = train_bpr_mf(
        train_pairs=train_pairs,
        user_pos=user_pos,
        n_users=len(user2idx),
        n_items=len(item2idx),
        factors=args.factors,
        epochs=args.epochs,
        lr=args.lr,
        reg=args.reg,
        neg_num=args.neg_num,
    )

    np.savez_compressed(
        emb_path,
        user_emb=user_emb,
        item_emb=item_emb,
        item_bias=item_bias,
        idx2item=idx2item,
    )
    log.info(f"embedding 已保存: {emb_path}")

    all_users = df_query["user_id"].unique().tolist()
    shuffle(all_users)
    total = len(all_users)

    n_split = max_threads
    n_len = max(1, total // n_split)

    clear_dir(tmp_dir)

    worker_id = 0
    for i in range(0, total, n_len):
        part_users = all_users[i : i + n_len]
        df_part = df_query[df_query["user_id"].isin(part_users)]
        recall(
            df_part,
            user2idx,
            idx2item,
            user_pos,
            user_emb,
            item_emb,
            item_bias,
            worker_id,
            tmp_dir,
            args.recall_num,
        )
        worker_id += 1

    multitasking.wait_for_tasks()
    log.info("合并任务")
    df_data = merge_recall_results(tmp_dir)

    log.debug(f"df_data.head():\n{df_data.head()}")

    if args.mode == "valid":
        log.info("计算召回指标")
        total_eval = df_query["user_id"].nunique()

        (
            hitrate_5,
            mrr_5,
            hitrate_10,
            mrr_10,
            hitrate_20,
            mrr_20,
            hitrate_40,
            mrr_40,
            hitrate_50,
            mrr_50,
        ) = evaluate(df_data, total_eval)

        log.debug(
            "\nimplicit mf metrics: \n"
            f"hitrate@5={hitrate_5:.6f}, mrr@5={mrr_5:.6f}, \n"
            f"hitrate@10={hitrate_10:.6f}, mrr@10={mrr_10:.6f}, \n"
            f"hitrate@20={hitrate_20:.6f}, mrr@20={mrr_20:.6f}, \n"
            f"hitrate@40={hitrate_40:.6f}, mrr@40={mrr_40:.6f}, \n"
            f"hitrate@50={hitrate_50:.6f}, mrr@50={mrr_50:.6f}\n"
        )

    if args.mode == "valid":
        recall_pkl_file = base_dir / "user_data" / "data" / "offline" / "recall_implicit_mf.pkl"
    else:
        recall_pkl_file = base_dir / "user_data" / "data" / "online" / "recall_implicit_mf.pkl"

    df_data.to_pickle(recall_pkl_file)
    log.info(f"召回结果已保存: {recall_pkl_file}")


if __name__ == "__main__":
    main()
