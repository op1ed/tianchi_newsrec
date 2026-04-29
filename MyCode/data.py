from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from utils import Logger

random.seed(2020)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="点击日志数据预处理")
    parser.add_argument(
        "--mode",
        choices=["valid", "online"],
        default="valid",
        help="valid: 构造线下验证集；online: 构造线上预测集",
    )
    parser.add_argument(
        "--logfile",
        default="test.log",
        help="日志文件名",
    )
    return parser.parse_args()


def build_logger(log_dir: Path, logfile: str):
    log_dir.mkdir(parents=True, exist_ok=True)
    return Logger(str(log_dir / logfile)).logger


def build_test_query(df_test_click: pd.DataFrame) -> pd.DataFrame:
    test_users = df_test_click["user_id"].drop_duplicates()
    return pd.DataFrame(
        {
            "user_id": test_users.values,
            "click_article_id": [-1] * len(test_users),
        }
    )


def data_offline(
    df_train_click: pd.DataFrame,
    output_dir: Path,
    log,
) -> None:
    """
    构造线下数据集
    """
    log.info("开始构造线下数据集")

    # 先排序，保证 tail(1) 是最后一次点击
    df_train_click = (
        df_train_click.sort_values(["user_id", "click_timestamp"])
        .reset_index(drop=True)
    )

    # 只从点击次数 >= 2 的用户里抽验证用户
    user_click_cnt = df_train_click.groupby("user_id").size()
    eligible_users = user_click_cnt[user_click_cnt >= 2].index.tolist()
    log.debug(f"eligible_users num: {len(eligible_users)}")

    val_num = min(20000, len(eligible_users))
    val_users = set(random.sample(eligible_users, val_num))

    log.debug(
        f"val_users num: {len(val_users)}"
    )

    click_list = []
    valid_query_list = []

    for user_id, g in tqdm(df_train_click.groupby("user_id"), desc="build offline data"):
        if user_id in val_users:
            valid_query_list.append(g.tail(1)[["user_id", "click_article_id"]])
            hist = g.iloc[:-1]
            if not hist.empty:
                click_list.append(hist)
        else:
            # user_id,click_article_id,click_timestamp
            # click_environment,click_deviceGroup,click_os
            # click_country,click_region,click_referrer_type
            click_list.append(g)

    df_click = pd.concat(click_list, sort=False).reset_index(drop=True)
    df_query = pd.concat(valid_query_list, sort=False).reset_index(drop=True)
    df_click = df_click.sort_values(["user_id", "click_timestamp"]).reset_index(drop=True)


    log.debug(f"df_query shape: {df_query.shape}, df_click shape: {df_click.shape}")
    log.debug(f"df_query head:\n{df_query.head()}")
    log.debug(f"df_click head:\n{df_click.head()}")

    output_dir.mkdir(parents=True, exist_ok=True)
    df_click.to_pickle(output_dir / "click.pkl")
    df_query.to_pickle(output_dir / "query.pkl")

    log.info(f"线下数据集保存完成: {output_dir}")


def data_online(
    df_train_click: pd.DataFrame,
    df_test_click: pd.DataFrame,
    output_dir: Path,
    log,
) -> None:
    log.info("开始构造线上数据集")

    df_query = build_test_query(df_test_click)

    df_click = pd.concat([df_train_click, df_test_click], ignore_index=True)
    df_click = df_click.sort_values(["user_id", "click_timestamp"]).reset_index(drop=True)

    log.debug(f"df_query shape: {df_query.shape}, df_click shape: {df_click.shape}")
    log.debug(f"df_query head:\n{df_query.head()}")
    log.debug(f"df_click head:\n{df_click.head()}")

    output_dir.mkdir(parents=True, exist_ok=True)
    df_click.to_pickle(output_dir / "click.pkl")
    df_query.to_pickle(output_dir / "query.pkl")

    log.info(f"线上数据集保存完成: {output_dir}")


def main() -> None:
    args = parse_args()

    base_dir = Path("..")
    log = build_logger(base_dir / "user_data" / "log", args.logfile)
    log.info(f"数据处理开始，mode: {args.mode}")

    train_path = base_dir / "tcdata" / "train_click_log.csv"
    test_path = base_dir / "tcdata" / "testA_click_log.csv"

    log.info(f"读取训练集: {train_path}")
    df_train_click = pd.read_csv(train_path)
    log.debug(f"df_train_click shape: {df_train_click.shape}")

    if args.mode == "valid":
        data_offline(
            df_train_click=df_train_click,
            output_dir=base_dir / "user_data" / "data" / "offline",
            log=log,
        )
    else:
        log.info(f"读取测试集: {test_path}")
        df_test_click = pd.read_csv(test_path)
        log.debug(f"df_test_click shape: {df_test_click.shape}")

        data_online(
            df_train_click=df_train_click,
            df_test_click=df_test_click,
            output_dir=base_dir / "user_data" / "data" / "online",
            log=log,
        )

    log.info("数据处理结束")


if __name__ == "__main__":
    main()