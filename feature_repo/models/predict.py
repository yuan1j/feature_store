from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.sql.functions import col, udf
from pyspark.sql.types import FloatType, StringType
import pandas as pd
import json
import os, sys
os.environ['PYSPARK_PYTHON'] = sys.executable

class AMLPredictor:
    """反洗钱预测器"""

    def __init__(self, model_path="model/aml_xgboost_model"):
        """初始化预测器"""
        self.spark = SparkSession.builder \
            .appName("AML Prediction") \
            .config("spark.driver.memory", "1g") \
            .config("spark.executor.memory", "1g") \
            .config("spark.executor.cores", "1") \
            .config("spark.sql.shuffle.partitions", "1") \
            .config("spark.sql.execution.arrow.pyspark.enabled", "false") \
            .config("spark.network.timeout", "1200s") \
             .config("spark.executor.heartbeatInterval", "120s") \
             .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
            .config("spark.sql.adaptive.enabled", "false") \
            .config("spark.sql.adaptive.coalescePartitions.enabled", "false") \
            .getOrCreate()

        # 加载模型
        self.model = PipelineModel.load(model_path)

        # 加载模型报告
        with open("model/model_report.json", "r") as f:
            self.report = json.load(f)

    def prepare_features(self, user_data):
        """准备特征数据"""

        # 如果输入是字典，转换为DataFrame
        if isinstance(user_data, dict):
            user_data = [user_data]

        # 转换为Spark DataFrame
        df = self.spark.createDataFrame(user_data)

        return df

    def predict(self, user_data):
        """进行预测"""

        # 准备数据
        features_df = self.prepare_features(user_data)

        # 缓存数据以避免重复计算
        features_df.cache()

        print("开始模型转换...")
        try:
            predictions = self.model.transform(features_df)
            print("模型转换完成")

            # 缓存预测结果
            predictions.cache()

            print("开始收集结果...")
            rows = predictions.collect()
            print("结果收集完成")

        except Exception as e:
            print(f"预测过程中出错: {e}")
            import traceback
            traceback.print_exc()
            raise

        # 提取预测结果
        results = []
        for row in rows:
            try:
                result = {
                    "user_id": row.user_id if hasattr(row, 'user_id') else "unknown",
                    "prediction": int(row.prediction),
                    "probability": float(row.probability[1]),
                    "is_high_risk": row.prediction == 1,
                    "risk_level": "高风险" if row.prediction == 1 else "低风险"
                }
                results.append(result)
            except Exception as e:
                print(f"处理行数据时出错: {e}")
                print(f"行内容: {row}")

        return results


    def predict_batch(self, user_data_list):
        """批量预测"""
        return self.predict(user_data_list)

    def get_model_info(self):
        """获取模型信息"""
        return self.report

    def close(self):
        """关闭Spark会话"""
        self.spark.stop()


def create_sample_user():
    """创建示例用户数据"""

    sample_user = {
        "user_id": "USER_TEST_001",
        "age": 45,
        "occupation": "self-employed",
        "country": "US",
        "avg_transaction_amount": 1500.0,
        "total_transactions_last_30d": 80,
        "transaction_frequency": 12.5,
        "max_transaction_amount": 25000.0,
        "transaction_amount_std": 1200.0,
        "account_age_days": 720,
        "num_accounts": 3,
        "avg_account_balance": 15000.0,
        "high_risk_country_flag": 0,
        "pep_flag": 1,  # 政治人物
        "suspicious_activity_count": 8,
        "unusual_transaction_pattern": 1,
        "login_frequency": 25.0,
        "device_changes": 3,
        "ip_changes": 15
    }

    return sample_user


def main():
    """主函数"""

    print("反洗钱风险预测系统")
    print("=" * 50)

    # 创建预测器
    predictor = AMLPredictor()

    try:
        # 获取模型信息
        model_info = predictor.get_model_info()
        print(f"\n模型信息:")
        print(f"- 模型类型: {model_info['model_info']['model_type']}")
        print(f"- 训练日期: {model_info['model_info']['training_date']}")
        print(f"- 模型性能 (AUC-ROC): {model_info['performance_metrics']['auc_roc']:.4f}")

        # 创建示例用户
        sample_user = create_sample_user()

        print(f"\n示例用户特征:")
        for key, value in sample_user.items():
            if key != "user_id":
                print(f"  {key}: {value}")

        # 进行预测
        print(f"\n进行风险预测...")
        results = predictor.predict(sample_user)

        # 显示结果
        result = results[0]
        print(f"\n预测结果:")
        print(f"用户ID: {result['user_id']}")
        print(f"预测标签: {result['prediction']}")
        print(f"风险概率: {result['probability']:.4f}")
        print(f"风险等级: {result['risk_level']}")
        print(f"是否高风险: {result['is_high_risk']}")

        # 特征重要性
        print(f"\nTop 5 重要特征:")
        feature_importance = model_info['feature_importance']
        for i, (feature, importance) in enumerate(list(feature_importance.items())[:5]):
            print(f"  {i + 1}. {feature}: {importance:.4f}")

        # 批量预测示例
        print(f"\n批量预测示例...")
        batch_users = [
            {**create_sample_user(), "user_id": "USER_TEST_002", "pep_flag": 0, "suspicious_activity_count": 2},
            {**create_sample_user(), "user_id": "USER_TEST_003", "max_transaction_amount": 5000.0,
             "unusual_transaction_pattern": 0}
        ]

        batch_results = predictor.predict_batch(batch_users)

        print(f"\n批量预测结果:")
        for res in batch_results:
            print(f"\n用户: {res['user_id']}")
            print(f"  风险等级: {res['risk_level']}, 概率: {res['probability']:.4f}")

    finally:
        predictor.close()


if __name__ == "__main__":
    main()