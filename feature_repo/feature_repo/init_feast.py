import pandas as pd
import numpy as np
from datetime import datetime
import feast
import os
os.chdir(os.path.dirname(__file__))

# 创建特征存储
def create_feature_store():
    print("初始化Feast特征存储...")

    # 应用特征定义
    os.system("feast apply")

    # 获取特征存储实例
    fs = feast.FeatureStore(repo_path=".")

    # 获取当前时间
    now = datetime.now()
    one_year_ago = now - pd.Timedelta(days=365)

    print(f"开始加载数据到在线存储...")
    print(f"时间范围: {one_year_ago} 到 {now}")

    # 加载数据到在线存储
    fs.materialize_incremental(end_date=now)

    print("数据加载完成!")
    # 验证特征存储
    print("\n验证特征存储...")

    # 获取在线特征
    user_ids = [f'USER_{i:05d}' for i in range(5)]
    online_features = fs.get_online_features(
        entity_rows=[{"user_id": uid} for uid in user_ids],
        features=[
            "aml_user_features:age",
            "aml_user_features:occupation",
            "aml_user_features:country",
            "aml_user_features:avg_transaction_amount",
            "aml_user_features:is_aml_risk",  # 标签特征
        ]
    ).to_df()

    print("在线特征示例:")
    print(online_features.head())

    # 获取离线存储信息
    print(f"\n离线存储统计:")

    # 添加时间戳列
    timestamps = [datetime.now()] * len(user_ids)  # 或使用具体的时间戳数据
    entity_df = pd.DataFrame({
        "user_id": user_ids,
        "event_timestamp": timestamps
    })

    training_df = fs.get_historical_features(
        entity_df=entity_df,
        features=[
            "aml_user_features:age",
            "aml_user_features:occupation",
            "aml_user_features:country",
            "aml_user_features:avg_transaction_amount",
            "aml_user_features:total_transactions_last_30d",
            "aml_user_features:is_aml_risk",  # 标签特征
        ]
    ).to_df()

    print("离线特征示例:")
    print(training_df.head())

    return fs


if __name__ == "__main__":
    create_feature_store()