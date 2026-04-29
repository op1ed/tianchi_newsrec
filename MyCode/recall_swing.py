from __future__ import annotations

import argparse
import heapq
import pickle
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from random import shuffle

import multitasking
import numpy as np
import pandas as pd
from tqdm import tqdm

from utils import Logger, evaluate


max_threads = multitasking.config["CPU_CORES"]
multitasking.set_max_threads(max_threads)
multitasking.set_engine("process")

random.seed(2020)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="swing 召回")
    parser.add_argument(
        "--mode",
        choices=["valid", "online"],
        default="valid",
        help="valid: 线下验证；online: 线上召回",
    )
    parser.add_argument(
        "--logfile",
        default="test.log",
        help="日志文件名",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=5.0,
        help="swing 平滑系数",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=100,
        help="prepare_topk_sim 中每个 item 保留的相似 item 数",
    )
    parser.add_argument(
        "--recent_k",
        type=int,
        default=1,
        help="recall 时使用用户最近多少次点击行为，即 user_item_dict[user_id][::-1][:recent_k]",
    )
    parser.add_argument(
        "--recall_num",
        type=int,
        default=50,
        help="每个用户最终保留多少个召回结果",
    )
    return parser.parse_args()


def build_logger(log_dir: Path, logfile: str):
    log_dir.mkdir(parents=True, exist_ok=True)
    return Logger(str(log_dir / logfile)).logger


def get_mode_paths(base_dir: Path, mode: str) -> tuple[Path, Path, Path]:
    if mode == "valid":
        data_dir = base_dir / "user_data" / "data" / "offline"
        sim_dir = base_dir / "user_data" / "sim" / "offline"
    else:
        data_dir = base_dir / "user_data" / "data" / "online"
        sim_dir = base_dir / "user_data" / "sim" / "online"

    sim_dir.mkdir(parents=True, exist_ok=True)
    click_path = data_dir / "click.pkl"
    query_path = data_dir / "query.pkl"
    sim_path = sim_dir / "swing_sim.pkl"
    return click_path, query_path, sim_path


def cal_sim(df: pd.DataFrame, alpha: float = 5.0):
    user_item_df = (
        df.groupby("user_id", sort=False)["click_article_id"]
        .agg(list)
        .reset_index()
    )
    user_item_dict = dict(
        zip(user_item_df["user_id"].values, user_item_df["click_article_id"].values)
    )

    item_user_df = (
        df.groupby("click_article_id", sort=False)["user_id"]
        .agg(list)
        .reset_index()
    )
    item_user_dict = dict(
        zip(item_user_df["click_article_id"].values, item_user_df["user_id"].values)
    )

    user_item_set = {user: set(items) for user, items in user_item_dict.items()}
    sim_dict = defaultdict(dict)

    for item, users in tqdm(item_user_dict.items(), desc="cal_sim"):
        if len(users) < 2:
            continue

        for user_u, user_v in combinations(users, 2):
            common_items = user_item_set[user_u] & user_item_set[user_v]
            if not common_items:
                continue

            weight = 1.0 / (alpha + len(common_items))

            for relate_item in common_items:
                if relate_item == item:
                    continue

                # 保持对称，不在乎先后顺序
                sim_dict[item][relate_item] = sim_dict[item].get(relate_item, 0.0) + weight
                sim_dict[relate_item][item] = sim_dict[relate_item].get(item, 0.0) + weight

    return dict(sim_dict), user_item_dict


def prepare_topk_sim(item_sim, topk: int = 100):
    item_sim_topk = {}
    for item, sim_items in tqdm(item_sim.items(), desc="prepare_topk"):
        item_sim_topk[item] = heapq.nlargest(
            topk, sim_items.items(), key=lambda x: x[1]
        )
    return item_sim_topk


@multitasking.task
def recall(
    df_query_part: pd.DataFrame,
    item_sim_topk,
    user_item_dict,
    worker_id: int,
    tmp_dir: Path,
    recent_k: int,
    recall_num: int,
):
    data_list = []

    for user_id, item_id in tqdm(df_query_part.values, desc=f"recall-{worker_id}"):
        rank = {}

        if user_id not in user_item_dict:
            continue

        interacted_items = user_item_dict[user_id][::-1][:recent_k]
        interacted_set = set(interacted_items)

        for loc, item in enumerate(interacted_items):
            decay = 0.7 ** loc
            sim_list = item_sim_topk.get(item)
            if not sim_list:
                continue

            for relate_item, wij in sim_list:
                if relate_item not in interacted_set:
                    rank.setdefault(relate_item, 0.0)
                    rank[relate_item] += wij * decay

        sim_items = heapq.nlargest(recall_num, rank.items(), key=lambda x: x[1])
        item_ids = [x[0] for x in sim_items]
        item_sim_scores = [x[1] for x in sim_items]

        df_temp = pd.DataFrame(
            {
                "user_id": user_id,
                "article_id": item_ids,
                "sim_score": item_sim_scores,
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


def clear_dir(dir_path: Path) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    for file_path in dir_path.iterdir():
        if file_path.is_file():
            file_path.unlink()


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
        f"swing 召回，mode: {args.mode}, alpha: {args.alpha}, topk: {args.topk}, "
        f"recent_k: {args.recent_k}, recall_num: {args.recall_num}"
    )

    click_path, query_path, sim_pkl_file = get_mode_paths(base_dir, args.mode)
    tmp_dir = base_dir / "user_data" / "tmp" / "swing"

    df_click = pd.read_pickle(click_path)
    df_query = pd.read_pickle(query_path)

    log.debug(f"df_click shape: {df_click.shape}")
    log.debug(f"df_query shape: {df_query.shape}")
    log.debug(f"df_click.head():\n{df_click.head()}")

    item_sim, user_item_dict = cal_sim(df_click, alpha=args.alpha)
    with open(sim_pkl_file, "wb") as f:
        pickle.dump(item_sim, f, protocol=pickle.HIGHEST_PROTOCOL)

    item_sim_topk = prepare_topk_sim(item_sim, topk=args.topk)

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
            item_sim_topk,
            user_item_dict,
            worker_id,
            tmp_dir,
            args.recent_k,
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
            "\nswing metrics: \n"
            f"hitrate@5={hitrate_5:.6f}, mrr@5={mrr_5:.6f}, \n"
            f"hitrate@10={hitrate_10:.6f}, mrr@10={mrr_10:.6f}, \n"
            f"hitrate@20={hitrate_20:.6f}, mrr@20={mrr_20:.6f}, \n"
            f"hitrate@40={hitrate_40:.6f}, mrr@40={mrr_40:.6f}, \n"
            f"hitrate@50={hitrate_50:.6f}, mrr@50={mrr_50:.6f}\n"
        )

    if args.mode == "valid":
        recall_pkl_file = (
            base_dir / "user_data" / "data" / "offline" / "recall_swing.pkl"
        )
    else:
        recall_pkl_file = (
            base_dir / "user_data" / "data" / "online" / "recall_swing.pkl"
        )

    df_data.to_pickle(recall_pkl_file)
    log.info(f"召回结果已保存: {recall_pkl_file}")


if __name__ == "__main__":
    main()