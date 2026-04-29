from __future__ import annotations

import argparse
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pandarallel import pandarallel

from utils import Logger


pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)

pandarallel.initialize()
warnings.filterwarnings("ignore")


user_item_dict = {}
itemcf_sim = {}
binetwork_sim = {}
swing_sim = {}
article_vec_map = {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="排序特征")

    parser.add_argument(
        "--mode",
        choices=["valid", "online"],
        default="valid",
        help="valid: 线下验证；online: 线上预测",
    )

    parser.add_argument(
        "--logfile",
        default="test.log",
        help="日志文件名",
    )

    # 新增：支持选择sim通道
    parser.add_argument(
        "--sim_channels",
        type=str,
        default="itemcf,binetwork,swing,w2v",
        help="启用的召回sim通道，逗号分隔: itemcf,binetwork,swing,w2v",
    )

    return parser.parse_args()


def build_logger(log_dir: Path, logfile: str):
    log_dir.mkdir(parents=True, exist_ok=True)
    return Logger(str(log_dir / logfile)).logger


def get_mode_paths(
    base_dir: Path,
    mode: str,
) -> tuple[Path, Path, Path, Path, Path, Path]:

    if mode == "valid":
        data_dir = base_dir / "user_data" / "data" / "offline"
        sim_dir = base_dir / "user_data" / "sim" / "offline"
    else:
        data_dir = base_dir / "user_data" / "data" / "online"
        sim_dir = base_dir / "user_data" / "sim" / "online"

    feature_path = data_dir / "recall_fusion.pkl"
    click_path = data_dir / "click.pkl"

    itemcf_sim_path = sim_dir / "itemcf_sim.pkl"
    binetwork_sim_path = sim_dir / "binetwork_sim.pkl"
    swing_sim_path = sim_dir / "swing_sim.pkl"
    article_w2v_path = data_dir / "article_w2v.pkl"

    return (
        feature_path,
        click_path,
        itemcf_sim_path,
        binetwork_sim_path,
        swing_sim_path,
        article_w2v_path,
    )


def load_pickle(file_path: Path):
    with open(file_path, "rb") as f:
        return pickle.load(f)


def cosine_distance(vector1, vector2) -> float:
    vector1 = np.asarray(vector1, dtype=np.float32)
    vector2 = np.asarray(vector2, dtype=np.float32)

    norm1 = np.linalg.norm(vector1)
    norm2 = np.linalg.norm(vector2)

    denom = norm1 * norm2

    if denom <= 1e-12:
        return 0.0

    return float(np.dot(vector1, vector2) / denom)


def func_itemcf_sum(x, num: int) -> float:
    user_id = x["user_id"]
    article_id = x["article_id"]

    interacted_items = user_item_dict[user_id][::-1][:num]

    sim_sum = 0.0

    for loc, item in enumerate(interacted_items):
        try:
            sim_sum += itemcf_sim[item][article_id] * (0.7 ** loc)
        except Exception:
            pass

    return sim_sum


def func_itemcf_last(x) -> float:
    user_id = x["user_id"]
    article_id = x["article_id"]

    last_item = user_item_dict[user_id][-1]

    sim = 0.0
    try:
        sim = itemcf_sim[last_item][article_id]
    except Exception:
        pass

    return sim


def func_binetwork_last(x) -> float:
    user_id = x["user_id"]
    article_id = x["article_id"]

    last_item = user_item_dict[user_id][-1]

    sim = 0.0
    try:
        sim = binetwork_sim[last_item][article_id]
    except Exception:
        pass

    return sim


def func_swing_sum(x, num: int) -> float:
    user_id = x["user_id"]
    article_id = x["article_id"]

    interacted_items = user_item_dict[user_id][::-1][:num]

    sim_sum = 0.0

    for loc, item in enumerate(interacted_items):
        try:
            sim_sum += swing_sim[item][article_id] * (0.7 ** loc)
        except Exception:
            pass

    return sim_sum


def func_swing_last(x) -> float:
    user_id = x["user_id"]
    article_id = x["article_id"]

    last_item = user_item_dict[user_id][-1]

    sim = 0.0
    try:
        sim = swing_sim[last_item][article_id]
    except Exception:
        pass

    return sim


def func_w2w_sum(x, num: int) -> float:
    user_id = x["user_id"]
    article_id = x["article_id"]

    interacted_items = user_item_dict[user_id][::-1][:num]

    sim_sum = 0.0

    for loc, item in enumerate(interacted_items):
        try:
            sim_sum += cosine_distance(
                article_vec_map[article_id],
                article_vec_map[item],
            ) * (0.7 ** loc)
        except Exception:
            pass

    return sim_sum


def func_w2w_last_sim(x) -> float:
    user_id = x["user_id"]
    article_id = x["article_id"]

    last_item = user_item_dict[user_id][-1]

    sim = 0.0

    try:
        sim = cosine_distance(
            article_vec_map[article_id],
            article_vec_map[last_item],
        )
    except Exception:
        pass

    return sim


def build_article_features(
    df_feature: pd.DataFrame,
    article_path: Path,
    log,
):
    df_article = pd.read_csv(article_path)

    df_article["created_at_ts"] = (
        df_article["created_at_ts"] / 1000
    ).astype(int)

    df_feature = df_feature.merge(
        df_article,
        how="left",
    )

    df_feature["created_at_datetime"] = pd.to_datetime(
        df_feature["created_at_ts"],
        unit="s",
    )

    log.debug(f"df_feature.shape:{df_feature.shape}")

    return df_feature, df_article


def build_user_history_stats(
    df_feature,
    df_click,
    df_article,
    log,
):
    df_click = (
        df_click
        .sort_values(
            ["user_id", "click_timestamp"]
        )
        .reset_index(drop=True)
    )

    df_click = df_click.rename(
        columns={
            "click_article_id":"article_id"
        }
    )

    df_click = df_click.merge(
        df_article,
        how="left",
    )

    df_click["click_timestamp"] = (
        df_click["click_timestamp"] / 1000
    )

    df_click["click_datetime"] = pd.to_datetime(
        df_click["click_timestamp"],
        unit="s",
        errors="coerce"
    )

    df_click["click_datetime_hour"] = (
        df_click["click_datetime"].dt.hour
    )

    ################################
    # 发布时间diff
    ################################
    df_click[
        "user_id_click_article_created_at_ts_diff"
    ] = (
        df_click.groupby("user_id")[
            "created_at_ts"
        ].diff()
    )

    df_temp = (
        df_click.groupby("user_id")[
            "user_id_click_article_created_at_ts_diff"
        ]
        .mean()
        .reset_index()
    )

    df_temp.columns = [
        "user_id",
        "user_id_click_article_created_at_ts_diff_mean"
    ]

    df_feature = df_feature.merge(
        df_temp,
        how="left",
    )

    ################################
    # 点击时间间隔
    ################################
    df_click[
        "user_id_click_diff"
    ] = (
        df_click.groupby("user_id")[
            "click_timestamp"
        ].diff()
    )

    df_temp = (
        df_click.groupby("user_id")[
            "user_id_click_diff"
        ]
        .mean()
        .reset_index()
    )

    df_temp.columns = [
        "user_id",
        "user_id_click_diff_mean"
    ]

    df_feature = df_feature.merge(
        df_temp,
        how="left"
    )

    ################################
    # 时效偏好
    ################################
    df_click[
        "click_timestamp_created_at_ts_diff"
    ] = (
        df_click["click_timestamp"]
        -
        df_click["created_at_ts"]
    )

    df_temp = (
        df_click.groupby("user_id")[
            "click_timestamp_created_at_ts_diff"
        ]
        .agg(
            user_click_timestamp_created_at_ts_diff_mean="mean",
            user_click_timestamp_created_at_ts_diff_std="std",
        )
        .reset_index()
    )

    df_feature = df_feature.merge(
        df_temp,
        how="left",
    )

    ################################
    # 小时偏好
    ################################
    df_temp = (
        df_click.groupby("user_id")[
            "click_datetime_hour"
        ]
        .agg(
            user_click_datetime_hour_std="std"
        )
        .reset_index()
    )

    df_feature = df_feature.merge(
        df_temp,
        how="left"
    )

    ################################
    # 字数特征
    ################################
    df_temp = (
        df_click.groupby("user_id")["words_count"]
        .agg(
            user_clicked_article_words_count_mean="mean",
            user_click_last_article_words_count=lambda x:x.iloc[-1],
        )
        .reset_index()
    )

    df_feature = df_feature.merge(
        df_temp,
        how="left"
    )

    ################################
    # 最后点击文章发布时间
    ################################
    df_temp = (
        df_click.groupby("user_id")["created_at_ts"]
        .agg(
            user_click_last_article_created_time="max"
        )
        .reset_index()
    )

    df_feature = df_feature.merge(
        df_temp,
        how="left"
    )

    ################################
    # 用户行为统计
    # 第一次点击时间
    # 最后一次点击时间
    # 时间跨度
    # 点击次数
    ################################
    df_temp = (
        df_click.groupby("user_id")["click_timestamp"]
        .agg(
            user_click_last_article_click_time=lambda x:x.iloc[-1],
            user_click_first_article_click_time=lambda x:x.iloc[0],
            user_click_time_span=lambda x:x.iloc[-1]-x.iloc[0],
            user_click_count="count",
        )
        .reset_index()
    )

    df_feature = df_feature.merge(
        df_temp,
        how="left"
    )

    ################################
    # 当前候选文章发布时间 - 用户最近点击文章的发布时间
    ################################
    df_feature[
        "user_last_click_created_at_ts_diff"
    ] = (
        df_feature["created_at_ts"]
        -
        df_feature[
            "user_click_last_article_created_time"
        ]
    )

    ################################
    # 当前候选文章发布时间 - 用户最近点击文章的时间
    ################################
    df_feature[
        "user_last_click_timestamp_diff"
    ] = (
        df_feature["created_at_ts"]
        -
        df_feature[
            "user_click_last_article_click_time"
        ]
    )

    df_feature[
        "user_last_click_words_count_diff"
    ] = (
        df_feature["words_count"]
        -
        df_feature[
            "user_click_last_article_words_count"
        ]
    )

    return df_feature, df_click


def build_count_features(
    df_feature,
    df_click,
    log,
):
    for cols in [
        ["article_id"],
        ["user_id","category_id"],
    ]:

        df_temp = (
            df_click
            .groupby(cols)
            .size()
            .reset_index(
                name=f"{'_'.join(cols)}_cnt"
            )
        )

        df_feature = df_feature.merge(
            df_temp,
            how="left"
        )

    return df_feature


def build_recall_features(
    df_feature,
    df_click,
    itemcf_sim_path,
    binetwork_sim_path,
    swing_sim_path,
    article_w2v_path,
    sim_channels,
    log,
):
    global user_item_dict
    global itemcf_sim
    global binetwork_sim
    global swing_sim
    global article_vec_map

    user_item_df = (
        df_click.groupby("user_id")["article_id"]
        .agg(list)
        .reset_index()
    )

    user_item_dict = dict(
        zip(
            user_item_df.user_id,
            user_item_df.article_id,
        )
    )

    sim_channels=set(sim_channels)

    log.info(
        f"启用sim channels:{sim_channels}"
    )

    ########################
    # itemcf
    ########################
    if "itemcf" in sim_channels:

        itemcf_sim = load_pickle(
            itemcf_sim_path
        )

        df_feature[
            "user_clicked_article_itemcf_sim_sum"
        ] = (
            df_feature[
                ["user_id","article_id"]
            ]
            .parallel_apply(
                lambda x:func_itemcf_sum(x,2),
                axis=1
            )
        )

        df_feature[
            "user_last_click_article_itemcf_sim"
        ] = (
            df_feature[
                ["user_id","article_id"]
            ]
            .parallel_apply(
                func_itemcf_last,
                axis=1
            )
        )

        log.info("itemcf特征完成")

    ########################
    # binetwork
    ########################
    if "binetwork" in sim_channels:

        binetwork_sim = load_pickle(
            binetwork_sim_path
        )

        df_feature[
            "user_last_click_article_binetwork_sim"
        ] = (
            df_feature[
                ["user_id","article_id"]
            ]
            .parallel_apply(
                func_binetwork_last,
                axis=1
            )
        )

        log.info("binetwork特征完成")

    ########################
    # swing
    ########################
    if "swing" in sim_channels:

        swing_sim = load_pickle(
            swing_sim_path
        )

        df_feature[
            "user_clicked_article_swing_sim_sum"
        ] = (
            df_feature[
                ["user_id","article_id"]
            ]
            .parallel_apply(
                lambda x:func_swing_sum(x,2),
                axis=1
            )
        )

        df_feature[
            "user_last_click_article_swing_sim"
        ] = (
            df_feature[
                ["user_id","article_id"]
            ]
            .parallel_apply(
                func_swing_last,
                axis=1
            )
        )

        log.info("swing特征完成")

    ########################
    # w2v
    ########################
    if "w2v" in sim_channels:

        article_vec_map = load_pickle(
            article_w2v_path
        )

        df_feature[
            "user_last_click_article_w2v_sim"
        ] = (
            df_feature[
                ["user_id","article_id"]
            ]
            .parallel_apply(
                func_w2w_last_sim,
                axis=1
            )
        )

        df_feature[
            "user_click_article_w2w_sim_sum"
        ] = (
            df_feature[
                ["user_id","article_id"]
            ]
            .parallel_apply(
                lambda x:func_w2w_sum(x,2),
                axis=1
            )
        )

        log.info("w2v特征完成")

    return df_feature


def main():

    args = parse_args()

    sim_channels = [
        x.strip()
        for x in args.sim_channels.split(",")
        if x.strip()
    ]

    base_dir = Path("..")

    log = build_logger(
        base_dir / "user_data" / "log",
        args.logfile,
    )

    log.info(
        f"排序特征 mode:{args.mode}"
    )

    (
        feature_path,
        click_path,
        itemcf_sim_path,
        binetwork_sim_path,
        swing_sim_path,
        article_w2v_path,
    ) = get_mode_paths(
        base_dir,
        args.mode,
    )

    df_feature = pd.read_pickle(
        feature_path
    )

    df_click = pd.read_pickle(
        click_path
    )

    df_feature, df_article = build_article_features(
        df_feature=df_feature,
        article_path=base_dir / "tcdata" / "articles.csv",
        log=log,
    )

    df_feature, df_click = build_user_history_stats(
        df_feature=df_feature,
        df_click=df_click,
        df_article=df_article,
        log=log,
    )

    df_feature = build_count_features(
        df_feature=df_feature,
        df_click=df_click,
        log=log,
    )

    df_feature = build_recall_features(
        df_feature=df_feature,
        df_click=df_click,
        itemcf_sim_path=itemcf_sim_path,
        binetwork_sim_path=binetwork_sim_path,
        swing_sim_path=swing_sim_path,
        article_w2v_path=article_w2v_path,
        sim_channels=sim_channels,
        log=log,
    )

    output_path = (
        feature_path.parent
        / "feature.pkl"
    )

    df_feature.to_pickle(
        output_path
    )

    log.info(
        f"特征文件已保存:{output_path}"
    )


if __name__ == "__main__":
    main()

