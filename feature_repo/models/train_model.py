from pyspark.sql import SparkSession
from pyspark.ml.feature import StringIndexer, VectorAssembler, OneHotEncoder
from pyspark.ml import Pipeline
from xgboost.spark import SparkXGBClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
import feast
import pandas as pd
import numpy as np
import json
import os
import sys
os.environ['PYSPARK_PYTHON'] = sys.executable



def create_spark_session():
    """创建Spark会话"""
    return SparkSession.builder \
        .appName("AML Prediction Model") \
        .config("spark.driver.memory", "4g") \
        .config("spark.executor.memory", "4g") \
        .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
        .config("spark.network.timeout", "800s") \
        .config("spark.executor.heartbeatInterval", "60s") \
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .getOrCreate()


def load_features_from_feast():
    """从Feast加载特征数据"""

    # 初始化Feast
    from feast import FeatureStore

    # 获取特征存储
    repo_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "feature_repo")
    fs = FeatureStore(repo_path=repo_path)

    # 获取所有用户ID
    entity_df = pd.DataFrame({
        "user_id": [f"USER_{i:05d}" for i in range(100)],
        "event_timestamp": pd.to_datetime(["2026-01-01"] * 100)
    })

    # 获取训练数据
    training_df = fs.get_historical_features(
        entity_df=entity_df,
        features=[
            "aml_user_features:age",
            "aml_user_features:occupation",
            "aml_user_features:country",
            "aml_user_features:avg_transaction_amount",
            "aml_user_features:total_transactions_last_30d",
            "aml_user_features:transaction_frequency",
            "aml_user_features:max_transaction_amount",
            "aml_user_features:transaction_amount_std",
            "aml_user_features:account_age_days",
            "aml_user_features:num_accounts",
            "aml_user_features:avg_account_balance",
            "aml_user_features:high_risk_country_flag",
            "aml_user_features:pep_flag",
            "aml_user_features:suspicious_activity_count",
            "aml_user_features:unusual_transaction_pattern",
            "aml_user_features:login_frequency",
            "aml_user_features:device_changes",
            "aml_user_features:ip_changes",
            "aml_user_features:is_aml_risk"
        ]
    ).to_df()

    return training_df


def train_model(spark, df):
    """训练XGBoost模型"""

    # 转换为Spark DataFrame
    spark_df = spark.createDataFrame(df)

    # 处理分类变量
    categorical_cols = ["occupation", "country"]

    # 对分类变量进行索引编码
    indexers = [
        StringIndexer(inputCol=col, outputCol=f"{col}_index", handleInvalid="keep")
        for col in categorical_cols
    ]

    # One-Hot编码
    encoder = OneHotEncoder(
        inputCols=[f"{col}_index" for col in categorical_cols],
        outputCols=[f"{col}_encoded" for col in categorical_cols]
    )

    # 特征列
    numeric_cols = [
        "age", "avg_transaction_amount", "total_transactions_last_30d",
        "transaction_frequency", "max_transaction_amount", "transaction_amount_std",
        "account_age_days", "num_accounts", "avg_account_balance",
        "high_risk_country_flag", "pep_flag", "suspicious_activity_count",
        "unusual_transaction_pattern", "login_frequency", "device_changes", "ip_changes"
    ]

    feature_cols = numeric_cols + [f"{col}_encoded" for col in categorical_cols]

    # 特征向量化
    assembler = VectorAssembler(
        inputCols=feature_cols,
        outputCol="features"
    )

    # 划分训练集和测试集
    train_df, test_df = spark_df.randomSplit([0.8, 0.2], seed=42)

    # 创建XGBoost分类器
    xgb_classifier = SparkXGBClassifier(
        features_col="features",
        label_col="is_aml_risk",
        num_workers=1,
        verbosity=0,  # 从1改为0，关闭详细输出
        random_state=42,
        missing=0.0,
        eval_metric="auc"
    )

    # 构建Pipeline
    pipeline = Pipeline(stages=indexers + [encoder, assembler, xgb_classifier])

    # 参数网格
    param_grid = ParamGridBuilder() \
        .addGrid(xgb_classifier.max_depth, [5]) \
        .addGrid(xgb_classifier.learning_rate, [0.1]) \
        .addGrid(xgb_classifier.n_estimators, [100]) \
        .build()

    # 评估器
    evaluator = BinaryClassificationEvaluator(
        labelCol="is_aml_risk",
        metricName="areaUnderROC"
    )

    # 交叉验证
    cv = CrossValidator(
        estimator=pipeline,
        estimatorParamMaps=param_grid,
        evaluator=evaluator,
        numFolds=2,
        seed=42
    )

    print("开始训练模型...")
    cv_model = cv.fit(train_df)

    # 在测试集上评估
    predictions = cv_model.transform(test_df)
    auc = evaluator.evaluate(predictions)

    print(f"\n模型性能评估:")
    print(f"AUC-ROC: {auc:.4f}")

    # 获取最佳模型
    best_model = cv_model.bestModel

    # 获取特征重要性
    xgb_model = best_model.stages[-1]
    feature_importance = xgb_model.get_feature_importances()

    return cv_model, predictions, auc, feature_importance


def generate_model_report(model, predictions, auc, feature_importance, df):
    """生成模型报告"""

    # 获取XGBoost模型参数的正确方式
    xgb_model = model.bestModel.stages[-1]

    report = {
        "model_info": {
            "model_type": "XGBoost Spark",
            "training_date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dataset_size": len(df),
            "positive_class_ratio": float(df["is_aml_risk"].mean())
        },
        "performance_metrics": {
            "auc_roc": float(auc),
            "accuracy": float(
                predictions.filter(predictions.prediction == predictions.is_aml_risk).count() / predictions.count())
        },
        "feature_importance": feature_importance,
        "model_parameters": {
            "best_params": {
                "max_depth": xgb_model.getMaxDepth() if hasattr(xgb_model, 'getMaxDepth') else getattr(xgb_model,
                                                                                                       'max_depth',
                                                                                                       'unknown'),
                "learning_rate": float(xgb_model.getLearningRate()) if hasattr(xgb_model,
                                                                               'getLearningRate') else getattr(
                    xgb_model, 'learning_rate', 'unknown'),
                "n_estimators": xgb_model.getNumRound() if hasattr(xgb_model, 'getNumRound') else getattr(xgb_model,
                                                                                                          'n_estimators',
                                                                                                          'unknown')
            }
        },
        "data_statistics": {
            "total_samples": len(df),
            "features_count": len(df.columns) - 2,  # 减去user_id和timestamp
            "class_distribution": {
                "non_risk": int((df["is_aml_risk"] == 0).sum()),
                "risk": int((df["is_aml_risk"] == 1).sum())
            }
        }
    }

    # 保存报告
    with open("model/model_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    print("\n模型报告已生成: model/model_report.json")

    # 打印报告摘要
    print("\n" + "=" * 50)
    print("反洗钱预测模型报告")
    print("=" * 50)
    print(f"模型性能 (AUC-ROC): {auc:.4f}")
    print(f"数据集大小: {len(df)} 条记录")
    print(f"风险用户比例: {df['is_aml_risk'].mean():.2%}")
    print(f"最佳参数:")
    print(f"  - Max Depth: {report['model_parameters']['best_params']['max_depth']}")
    print(f"  - Learning Rate: {report['model_parameters']['best_params']['learning_rate']}")
    print(f"  - N Estimators: {report['model_parameters']['best_params']['n_estimators']}")

    return report


def save_model(model):
    """保存模型"""
    model.bestModel.write().overwrite().save("model/aml_xgboost_model")
    print("模型已保存到: model/aml_xgboost_model")


def main():
    """主函数"""

    print("开始反洗钱预测模型训练流程...")

    # 创建Spark会话
    spark = create_spark_session()

    try:
        # 从Feast加载特征
        print("\n1. 从Feast加载特征数据...")
        df = load_features_from_feast()
        print(f"加载了 {len(df)} 条记录")

        # 训练模型
        print("\n2. 训练XGBoost模型...")
        model, predictions, auc, feature_importance = train_model(spark, df)

        # 生成报告
        print("\n3. 生成模型报告...")
        report = generate_model_report(model, predictions, auc, feature_importance, df)

        # 保存模型
        print("\n4. 保存模型...")
        save_model(model)

        print("\n训练流程完成！")

    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        raise
    finally:
        spark.stop()


if __name__ == "__main__":
    main()