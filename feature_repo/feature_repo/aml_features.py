from datetime import timedelta
from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, Int32, Int64, String


# 定义数据源
aml_source = FileSource(
    path="data/aml_data.parquet",
    timestamp_field="timestamp"
)

# 定义实体
user = Entity(
    name="user",
    description="用户实体",
    join_keys=["user_id"]
)

# 定义特征视图
aml_features_view = FeatureView(
    name="aml_user_features",
    entities=[user],
    ttl=timedelta(days=365),
    schema=[
        Field(name="age", dtype=Int32),
        Field(name="occupation", dtype=String),
        Field(name="country", dtype=String),
        Field(name="avg_transaction_amount", dtype=Float32),
        Field(name="total_transactions_last_30d", dtype=Int32),
        Field(name="transaction_frequency", dtype=Float32),
        Field(name="max_transaction_amount", dtype=Float32),
        Field(name="transaction_amount_std", dtype=Float32),
        Field(name="account_age_days", dtype=Int32),
        Field(name="num_accounts", dtype=Int32),
        Field(name="avg_account_balance", dtype=Float32),
        Field(name="high_risk_country_flag", dtype=Int32),
        Field(name="pep_flag", dtype=Int32),
        Field(name="suspicious_activity_count", dtype=Int32),
        Field(name="unusual_transaction_pattern", dtype=Int32),
        Field(name="login_frequency", dtype=Float32),
        Field(name="device_changes", dtype=Int32),
        Field(name="ip_changes", dtype=Int32),
        Field(name="is_aml_risk", dtype=Int32)  # 标签
    ],
    source=aml_source,
    online=True
)