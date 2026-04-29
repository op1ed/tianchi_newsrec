from __future__ import annotations

import argparse
import gc
import random
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd
from sklearn.model_selection import GroupKFold

from utils import Logger, evaluate, gen_sub

warnings.filterwarnings("ignore")

SEED = 2020
random.seed(SEED)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="lightgbm 精排")
    parser.add_argument(
        "--mode",
        choices=["valid", "online"],
        default="valid",
        help="valid: 线下验证；online: 全量训练并预测",
    )
    parser.add_argument(
        "--logfile",
        default="rank_lgb.log",
        help="日志文件名",
    )
    parser.add_argument(
        "--n_splits",
        type=int,
        default=5,
        help="valid 模式下 GroupKFold 折数",
    )
    parser.add_argument(
        "--num_leaves",
        type=int,
        default=64,
        help="LightGBM num_leaves",
    )
    parser.add_argument(
        "--max_depth",
        type=int,
        default=10,
        help="LightGBM max_depth",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=0.05,
        help="LightGBM learning_rate",
    )
    parser.add_argument(
        "--n_estimators",
        type=int,
        default=10000,
        help="LightGBM n_estimators",
    )
    parser.add_argument(
        "--subsample",
        type=float,
        default=0.8,
        help="LightGBM subsample",
    )
    parser.add_argument(
        "--feature_fraction",
        type=float,
        default=0.8,
        help="LightGBM feature_fraction",
    )
    parser.add_argument(
        "--reg_alpha",
        type=float,
        default=0.5,
        help="L1 正则",
    )
    parser.add_argument(
        "--reg_lambda",
        type=float,
        default=0.5,
        help="L2 正则",
    )
    parser.add_argument(
        "--early_stopping_rounds",
        type=int,
        default=100,
        help="valid 模式下早停轮数",
    )
    parser.add_argument(
        "--verbose_eval",
        type=int,
        default=100,
        help="训练日志打印间隔",
    )
    return parser.parse_args()


def build_logger(log_dir: Path, logfile: str):
    log_dir.mkdir(parents=True, exist_ok=True)
    return Logger(str(log_dir / logfile)).logger


def get_paths(base_dir: Path) -> dict[str, Path]:
    offline_data_dir = base_dir / "user_data" / "data" / "offline"
    online_data_dir = base_dir / "user_data" / "data" / "online"

    model_dir = base_dir / "user_data" / "model" / "offline"
    result_dir = base_dir / "prediction_result"

    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    return {
        "offline_feature_path": offline_data_dir / "feature.pkl",
        "offline_query_path": offline_data_dir / "query.pkl",
        "online_feature_path": online_data_dir / "feature.pkl",
        "encoder_path": model_dir / "feature_encoders.pkl",
        "model_dir": model_dir,
        "result_dir": result_dir,
        "valid_oof_path": offline_data_dir / "lgb_oof.pkl",
        "valid_importance_path": offline_data_dir / "lgb_importance.csv",
        "online_pred_path": online_data_dir / "lgb_pred.pkl",
    }


def fit_object_encoders(
    df: pd.DataFrame,
    encoder_path: Path,
    log,
) -> pd.DataFrame:
    """
    在训练集上拟合 object 列编码器，并保存。
    """
    df = df.copy()
    obj_cols = df.select_dtypes(include=["object"]).columns.tolist()

    if obj_cols:
        log.info(f"开始拟合 object 编码器，object 列: {obj_cols}")
    else:
        log.info("未发现 object 列，无需拟合编码器")

    encoders: dict[str, dict[str, int]] = {}

    for col in obj_cols:
        values = df[col].astype(str)
        uniq_values = sorted(values.unique().tolist())
        mapping = {v: i for i, v in enumerate(uniq_values)}
        encoders[col] = mapping
        df[col] = values.map(mapping).astype("int32")

    encoder_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(encoders, encoder_path)
    log.info(f"编码器已保存: {encoder_path}")

    return df


def transform_object_encoders(
    df: pd.DataFrame,
    encoder_path: Path,
    log,
) -> pd.DataFrame:
    """
    使用训练集拟合好的编码器对数据做 transform。
    未见过的新类别统一映射成 -1。
    """
    df = df.copy()

    if not encoder_path.exists():
        raise FileNotFoundError(f"未找到编码器文件: {encoder_path}")

    encoders: dict[str, dict[str, int]] = joblib.load(encoder_path)
    log.info(f"开始加载并应用 object 编码器: {encoder_path}")

    for col, mapping in encoders.items():
        if col not in df.columns:
            log.warning(f"当前数据缺少列 {col}，跳过该列编码")
            continue

        values = df[col].astype(str)
        df[col] = values.map(lambda x: mapping.get(x, -1)).astype("int32")

    return df


def get_feature_names(df: pd.DataFrame, log) -> list[str]:
    exclude_cols = {
        "label",
        "user_id",
        "article_id",
        "created_at_datetime",
        "click_datetime",
    }

    datetime_cols = set(
        df.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns.tolist()
    )
    exclude_cols.update(datetime_cols)

    feature_names = [c for c in df.columns if c not in exclude_cols]
    feature_names.sort()

    if not feature_names:
        raise ValueError("没有可用特征列，请检查 feature.pkl")

    log.info(f"特征列数: {len(feature_names)}")
    log.debug(f"feature_names: {feature_names}")
    return feature_names


def build_model(args: argparse.Namespace) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        num_leaves=args.num_leaves,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        n_estimators=args.n_estimators,
        subsample=args.subsample,
        feature_fraction=args.feature_fraction,
        reg_alpha=args.reg_alpha,
        reg_lambda=args.reg_lambda,
        random_state=SEED,
        importance_type="gain",
        objective="binary",
        metric=None,
        n_jobs=-1,
    )


def log_valid_metrics(df_oof: pd.DataFrame, df_query: pd.DataFrame, log) -> None:
    total = df_query[df_query["click_article_id"] != -1]["user_id"].nunique()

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
    ) = evaluate(df_oof, total)

    log.info(
        "\nlightgbm valid metrics:\n"
        f"hitrate@5={hitrate_5:.6f}, mrr@5={mrr_5:.6f}\n"
        f"hitrate@10={hitrate_10:.6f}, mrr@10={mrr_10:.6f}\n"
        f"hitrate@20={hitrate_20:.6f}, mrr@20={mrr_20:.6f}\n"
        f"hitrate@40={hitrate_40:.6f}, mrr@40={mrr_40:.6f}\n"
        f"hitrate@50={hitrate_50:.6f}, mrr@50={mrr_50:.6f}"
    )


def run_valid(
    df_feature: pd.DataFrame,
    df_query: pd.DataFrame,
    args: argparse.Namespace,
    paths: dict[str, Path],
    log,
) -> None:
    df_train = df_feature[df_feature["label"].notnull()].copy()
    df_train["label"] = df_train["label"].astype(int)

    if df_train.empty:
        raise ValueError("valid 模式下没有可训练样本")

    # valid 模式下，直接在 offline 全部有标签样本上拟合编码器
    df_train = fit_object_encoders(
        df=df_train,
        encoder_path=paths["encoder_path"],
        log=log,
    )

    feature_names = get_feature_names(df_train, log)

    oof_list = []
    importance_list = []

    kfold = GroupKFold(n_splits=args.n_splits)

    for fold_id, (trn_idx, val_idx) in enumerate(
        kfold.split(
            df_train[feature_names],
            df_train["label"],
            groups=df_train["user_id"],
        )
    ):
        log.info(f"开始训练 Fold {fold_id + 1}/{args.n_splits}")

        x_train = df_train.iloc[trn_idx][feature_names]
        y_train = df_train.iloc[trn_idx]["label"]

        x_val = df_train.iloc[val_idx][feature_names]
        y_val = df_train.iloc[val_idx]["label"]

        model = build_model(args)
        model.fit(
            x_train,
            y_train,
            eval_set=[(x_train, y_train), (x_val, y_val)],
            eval_names=["train", "valid"],
            eval_metric="auc",
            callbacks=[
                lgb.early_stopping(args.early_stopping_rounds),
                lgb.log_evaluation(args.verbose_eval),
            ],
        )

        val_pred = model.predict_proba(
            x_val,
            num_iteration=model.best_iteration_,
        )[:, 1]

        df_oof_fold = df_train.iloc[val_idx][["user_id", "article_id", "label"]].copy()
        df_oof_fold["pred"] = val_pred
        oof_list.append(df_oof_fold)

        df_importance_fold = pd.DataFrame(
            {
                "feature_name": feature_names,
                "importance": model.feature_importances_,
                "fold": fold_id,
            }
        )
        importance_list.append(df_importance_fold)

        del x_train, y_train, x_val, y_val, model
        gc.collect()

    df_oof = pd.concat(oof_list, ignore_index=True, sort=False)
    df_oof = df_oof.sort_values(
        ["user_id", "pred"], ascending=[True, False]
    ).reset_index(drop=True)
    df_oof.to_pickle(paths["valid_oof_path"])
    log.info(f"OOF 结果已保存: {paths['valid_oof_path']}")

    df_importance = pd.concat(importance_list, ignore_index=True, sort=False)
    df_importance = (
        df_importance.groupby("feature_name", as_index=False)["importance"]
        .mean()
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    df_importance.to_csv(
        paths["valid_importance_path"],
        index=False,
        encoding="utf-8-sig",
    )
    log.info(f"特征重要性已保存: {paths['valid_importance_path']}")
    log.debug(f"top importance:\n{df_importance.head(30)}")

    log_valid_metrics(df_oof, df_query, log)


def run_online(
    df_train_feature: pd.DataFrame,
    df_test_feature: pd.DataFrame,
    args: argparse.Namespace,
    paths: dict[str, Path],
    log,
) -> None:
    """
    online 模式:
    - 用全部有标签样本训练
    - 对 online 无标签样本预测
    - 编码器只在训练集拟合，再 transform 测试集
    """
    df_train = df_train_feature[df_train_feature["label"].notnull()].copy()
    df_train["label"] = df_train["label"].astype(int)

    df_test = df_test_feature.copy()

    if df_train.empty:
        raise ValueError("online 模式下训练集为空，请检查 offline/feature.pkl")
    if df_test.empty:
        raise ValueError("online 模式下预测集为空，请检查 online/feature.pkl")

    log.info(f"online 训练集 shape: {df_train.shape}")
    log.info(f"online 预测集 shape: {df_test.shape}")

    # 先在训练集拟合 encoder，并保存
    df_train = fit_object_encoders(
        df=df_train,
        encoder_path=paths["encoder_path"],
        log=log,
    )

    # 再对预测集做 transform，保证映射一致
    df_test = transform_object_encoders(
        df=df_test,
        encoder_path=paths["encoder_path"],
        log=log,
    )

    feature_names = get_feature_names(df_train, log)

    model = build_model(args)
    model.fit(
        df_train[feature_names],
        df_train["label"],
        eval_set=[(df_train[feature_names], df_train["label"])],
        eval_names=["train"],
        eval_metric="auc",
        callbacks=[
            lgb.log_evaluation(args.verbose_eval),
        ],
    )

    model_path = paths["model_dir"] / "lgb_online.pkl"
    joblib.dump(model, model_path)
    log.info(f"online 全量模型已保存: {model_path}")

    prediction = df_test[["user_id", "article_id"]].copy()
    prediction["pred"] = model.predict_proba(df_test[feature_names])[:, 1]

    prediction = prediction.sort_values(
        ["user_id", "pred"], ascending=[True, False]
    ).reset_index(drop=True)
    prediction.to_pickle(paths["online_pred_path"])
    log.info(f"线上预测明细已保存: {paths['online_pred_path']}")

    df_sub = gen_sub(prediction)
    df_sub = df_sub.sort_values(["user_id"]).reset_index(drop=True)

    result_path = paths["result_dir"] / "result.csv"
    df_sub.to_csv(result_path, index=False)
    log.info(f"提交文件已保存: {result_path}")


def main() -> None:
    args = parse_args()

    base_dir = Path("..")
    paths = get_paths(base_dir)
    log = build_logger(base_dir / "user_data" / "log", args.logfile)

    log.info(f"lightgbm 精排开始, mode={args.mode}")

    offline_feature_path = paths["offline_feature_path"]
    if not offline_feature_path.exists():
        raise FileNotFoundError(f"未找到 offline 特征文件: {offline_feature_path}")

    df_offline_feature = pd.read_pickle(offline_feature_path)
    log.info(
        f"读取 offline 特征成功: {offline_feature_path}, "
        f"shape={df_offline_feature.shape}"
    )

    if args.mode == "valid":
        offline_query_path = paths["offline_query_path"]
        if not offline_query_path.exists():
            raise FileNotFoundError(f"未找到 offline query 文件: {offline_query_path}")

        df_query = pd.read_pickle(offline_query_path)
        log.info(
            f"读取 offline query 成功: {offline_query_path}, "
            f"shape={df_query.shape}"
        )

        run_valid(
            df_feature=df_offline_feature,
            df_query=df_query,
            args=args,
            paths=paths,
            log=log,
        )
    else:
        online_feature_path = paths["online_feature_path"]
        if not online_feature_path.exists():
            raise FileNotFoundError(f"未找到 online 特征文件: {online_feature_path}")

        df_online_feature = pd.read_pickle(online_feature_path)
        log.info(
            f"读取 online 特征成功: {online_feature_path}, "
            f"shape={df_online_feature.shape}"
        )

        run_online(
            df_train_feature=df_offline_feature,
            df_test_feature=df_online_feature,
            args=args,
            paths=paths,
            log=log,
        )

    log.info("lightgbm 精排结束")


if __name__ == "__main__":
    main()