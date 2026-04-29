from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from utils import Logger, evaluate


# 全量通道都纳入，是否启用由权重控制
ALL_CHANNELS = ["w2v", "swing", "itemcf", "binetwork"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="多通道召回融合")

    parser.add_argument(
        "--mode",
        choices=["valid", "online"],
        default="valid",
        help="valid: 线下验证；online: 线上召回",
    )
    parser.add_argument(
        "--logfile",
        default="fusion.log",
        help="日志文件名",
    )
    parser.add_argument(
        "--channels",
        default=",".join(ALL_CHANNELS),
        help="参与融合的通道，默认包含全部通道",
    )
    parser.add_argument(
        "--weights",
        default="w2v:1.0,swing:1.0,itemcf:1.0,binetwork:1.0",
        help=(
            "各通道权重，格式: "
            "w2v:1.0,swing:1.0,itemcf:1.0,binetwork:1.0。"
            "不想用某个通道时，直接设为 0"
        ),
    )
    parser.add_argument(
        "--norm_method",
        choices=["minmax", "zscore", "rank"],
        default="minmax",
        help="通道内分数归一化方式",
    )
    parser.add_argument(
        "--recall_num",
        type=int,
        default=50,
        help="每个用户最终保留多少个召回结果",
    )
    parser.add_argument(
        "--fill_missing_score",
        type=float,
        default=0.0,
        help="某候选未出现在某个通道时，该通道分数填充值",
    )

    return parser.parse_args()


def build_logger(log_dir: Path, logfile: str):
    log_dir.mkdir(parents=True, exist_ok=True)
    return Logger(str(log_dir / logfile)).logger


def get_mode_paths(base_dir: Path, mode: str) -> tuple[Path, Path, Path]:
    if mode == "valid":
        data_dir = base_dir / "user_data" / "data" / "offline"
    else:
        data_dir = base_dir / "user_data" / "data" / "online"

    query_path = data_dir / "query.pkl"
    fusion_path = data_dir / "recall_fusion.pkl"
    return data_dir, query_path, fusion_path


def parse_channels(channels_str: str) -> list[str]:
    channels = [x.strip() for x in channels_str.split(",") if x.strip()]
    if not channels:
        raise ValueError("--channels 不能为空")

    for channel in channels:
        if channel not in ALL_CHANNELS:
            raise ValueError(
                f"未知通道: {channel}，当前仅支持: {','.join(ALL_CHANNELS)}"
            )
    return channels


def parse_weights(weights_str: str, channels: list[str]) -> dict[str, float]:
    """
    返回权重字典
    """
    # 默认全通道权重先置 1
    weights = {channel: 1.0 for channel in channels}

    if not weights_str.strip():
        return weights

    for pair in weights_str.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if ":" not in pair:
            raise ValueError(f"无效 weights 配置: {pair}，应为 channel:weight")

        channel, weight = pair.split(":", 1)
        channel = channel.strip()
        weight = float(weight.strip())

        if channel not in channels:
            raise ValueError(f"weights 中出现未声明通道: {channel}")

        weights[channel] = weight

    return weights


def normalize_scores(df: pd.DataFrame, method: str) -> pd.DataFrame:
    """
    对每个 user 在单个通道内做归一化
    输入列至少包含: user_id, article_id, sim_score
    输出新增: norm_score
    """
    df = df.copy()

    if df.empty:
        df["norm_score"] = pd.Series(dtype=np.float32)
        return df

    if method == "minmax":
        stat_df = df.groupby("user_id")["sim_score"].agg(["min", "max"]).reset_index()
        df = df.merge(stat_df, on="user_id", how="left")
        denom = df["max"] - df["min"]
        df["norm_score"] = np.where(
            denom > 1e-12,
            (df["sim_score"] - df["min"]) / denom,
            1.0,
        )
        df = df.drop(columns=["min", "max"])
        return df

    if method == "zscore":
        stat_df = df.groupby("user_id")["sim_score"].agg(["mean", "std"]).reset_index()
        df = df.merge(stat_df, on="user_id", how="left")
        std = df["std"].fillna(0.0)
        raw = np.where(
            std > 1e-12,
            (df["sim_score"] - df["mean"]) / std,
            0.0,
        )
        # 压到 0~1
        df["norm_score"] = 1.0 / (1.0 + np.exp(-raw))
        df = df.drop(columns=["mean", "std"])
        return df

    if method == "rank":
        df["rank"] = df.groupby("user_id")["sim_score"].rank(
            method="first", ascending=False
        )
        df["cnt"] = df.groupby("user_id")["article_id"].transform("count")
        df["norm_score"] = 1.0 - (df["rank"] - 1.0) / df["cnt"].clip(lower=1.0)
        df = df.drop(columns=["rank", "cnt"])
        return df

    raise ValueError(f"不支持的归一化方式: {method}")


def load_single_channel(
    data_dir: Path,
    channel: str,
    norm_method: str,
    weight: float,
    log,
) -> pd.DataFrame:
    file_path = data_dir / f"recall_{channel}.pkl"
    if not file_path.exists():
        raise FileNotFoundError(f"未找到通道召回结果: {file_path}")

    df = pd.read_pickle(file_path)

    expected_cols = {"user_id", "article_id", "sim_score", "label"}
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"{file_path} 缺少字段: {missing_cols}")

    df = df[["user_id", "article_id", "sim_score", "label"]].copy()
    df["user_id"] = df["user_id"].astype(int)
    df["article_id"] = df["article_id"].astype(int)
    df["label"] = df["label"].astype(float)

    # 单通道内归一化
    df = normalize_scores(df, norm_method)

    # 加权
    df["weighted_score"] = df["norm_score"] * weight
    df["channel"] = channel

    log.info(
        f"加载通道 {channel}: shape={df.shape}, weight={weight}, norm_method={norm_method}"
    )

    return df[
        ["user_id", "article_id", "label", "channel", "norm_score", "weighted_score"]
    ]


def fuse_channels(
    channel_dfs: list[pd.DataFrame],
    channels: list[str],
    fill_missing_score: float,
    recall_num: int,
) -> pd.DataFrame:
    merged = pd.concat(channel_dfs, ignore_index=True, sort=False)

    # 融合总分
    fused = (
        merged.groupby(["user_id", "article_id"], as_index=False)
        .agg(
            label=("label", "first"),  
            pred=("weighted_score", "sum"),  # 按加权分数求和
        )
    )

    # 保留各通道归一化后的分数，便于排查
    for channel in channels:
        part = merged[merged["channel"] == channel][
            ["user_id", "article_id", "norm_score"]
        ].rename(columns={"norm_score": f"score_{channel}"})

        fused = fused.merge(part, on=["user_id", "article_id"], how="left")
        fused[f"score_{channel}"] = fused[f"score_{channel}"].fillna(
            fill_missing_score
        )

    # 取每个 user topN
    fused = fused.sort_values(
        ["user_id", "pred"], ascending=[True, False]
    ).reset_index(drop=True)

    fused["rank"] = fused.groupby("user_id")["pred"].rank(
        method="first", ascending=False
    )
    fused = fused[fused["rank"] <= recall_num].drop(columns=["rank"]).reset_index(
        drop=True
    )

    return fused


def log_metrics(df_data: pd.DataFrame, total_eval: int, log, prefix: str = "fusion"):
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
    ) = evaluate(df_data[df_data["label"].notnull()], total_eval)

    log.debug(
        f"\n{prefix} metrics: \n"
        f"hitrate@5={hitrate_5:.6f}, mrr@5={mrr_5:.6f}, \n"
        f"hitrate@10={hitrate_10:.6f}, mrr@10={mrr_10:.6f}, \n"
        f"hitrate@20={hitrate_20:.6f}, mrr@20={mrr_20:.6f}, \n"
        f"hitrate@40={hitrate_40:.6f}, mrr@40={mrr_40:.6f}, \n"
        f"hitrate@50={hitrate_50:.6f}, mrr@50={mrr_50:.6f}\n"
    )

    print(
        f"{prefix} metrics:\n"
        f"hitrate@5={hitrate_5:.6f}, mrr@5={mrr_5:.6f}\n"
        f"hitrate@10={hitrate_10:.6f}, mrr@10={mrr_10:.6f}\n"
        f"hitrate@20={hitrate_20:.6f}, mrr@20={mrr_20:.6f}\n"
        f"hitrate@40={hitrate_40:.6f}, mrr@40={mrr_40:.6f}\n"
        f"hitrate@50={hitrate_50:.6f}, mrr@50={mrr_50:.6f}"
    )


def main() -> None:
    args = parse_args()

    base_dir = Path("..")
    log = build_logger(base_dir / "user_data" / "log", args.logfile)

    channels = parse_channels(args.channels)
    weights = parse_weights(args.weights, channels)
    data_dir, query_path, fusion_path = get_mode_paths(base_dir, args.mode)

    log.info(
        f"融合召回开始，mode={args.mode}, channels={channels}, weights={weights}, "
        f"norm_method={args.norm_method}, recall_num={args.recall_num}, "
        f"fill_missing_score={args.fill_missing_score}"
    )

    # 即使某通道权重为 0，也照样读入并参与流程，只是最终贡献为 0
    channel_dfs = []
    for channel in channels:
        df_channel = load_single_channel(
            data_dir=data_dir,
            channel=channel,
            norm_method=args.norm_method,
            weight=weights[channel],
            log=log,
        )
        channel_dfs.append(df_channel)

    df_data = fuse_channels(
        channel_dfs=channel_dfs,
        channels=channels,
        fill_missing_score=args.fill_missing_score,
        recall_num=args.recall_num,
    )

    log.debug(f"df_data shape: {df_data.shape}")
    log.debug(f"df_data.head():\n{df_data.head()}")

    if args.mode == "valid":
        df_query = pd.read_pickle(query_path)
        total_eval = df_query[df_query["click_article_id"] != -1]["user_id"].nunique()
        log.info("计算融合召回指标")
        log_metrics(df_data, total_eval, log, prefix="fusion")

    fusion_path.parent.mkdir(parents=True, exist_ok=True)
    df_data.to_pickle(fusion_path)
    log.info(f"融合召回结果已保存: {fusion_path}")

    print(f"saved to: {fusion_path}")


if __name__ == "__main__":
    main()