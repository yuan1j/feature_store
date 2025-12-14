import os.path

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random


def generate_aml_data(num_records=10000):
    """生成反洗钱模拟数据"""

    np.random.seed(42)

    # 生成时间戳
    end_time = datetime.now()
    start_time = end_time - timedelta(days=365)
    timestamps = [start_time + timedelta(days=np.random.randint(0, 365),
                                         hours=np.random.randint(0, 24))
                  for _ in range(num_records)]

    data = {
        'user_id': [f'USER_{i:05d}' for i in range(num_records)],
        'timestamp': timestamps,
        'age': np.random.randint(18, 80, num_records),
        'occupation': np.random.choice(['employed', 'self-employed', 'unemployed', 'retired'], num_records),
        'country': np.random.choice(['US', 'UK', 'CN', 'DE', 'FR', 'JP'], num_records),

        # 交易特征
        'avg_transaction_amount': np.random.exponential(1000, num_records),
        'total_transactions_last_30d': np.random.poisson(50, num_records),
        'transaction_frequency': np.random.uniform(0.1, 10.0, num_records),
        'max_transaction_amount': np.random.exponential(5000, num_records),
        'transaction_amount_std': np.random.exponential(500, num_records),

        # 账户特征
        'account_age_days': np.random.randint(30, 3650, num_records),
        'num_accounts': np.random.randint(1, 5, num_records),
        'avg_account_balance': np.random.exponential(10000, num_records),

        # 风险相关特征
        'high_risk_country_flag': np.random.binomial(1, 0.1, num_records),
        'pep_flag': np.random.binomial(1, 0.05, num_records),  # 政治人物标记
        'suspicious_activity_count': np.random.poisson(2, num_records),
        'unusual_transaction_pattern': np.random.binomial(1, 0.15, num_records),

        # 行为特征
        'login_frequency': np.random.uniform(1, 100, num_records),
        'device_changes': np.random.poisson(1, num_records),
        'ip_changes': np.random.poisson(3, num_records),

        # 标签 (目标变量)
        'is_aml_risk': np.zeros(num_records, dtype=int)
    }

    df = pd.DataFrame(data)

    # 根据特征生成风险标签（模拟真实情况）
    risk_prob = (
            0.1 * df['high_risk_country_flag'] +
            0.2 * df['pep_flag'] +
            0.15 * (df['suspicious_activity_count'] > 5).astype(int) +
            0.15 * df['unusual_transaction_pattern'] +
            0.1 * (df['max_transaction_amount'] > 10000).astype(int) +
            0.1 * (df['transaction_frequency'] > 8).astype(int) +
            0.1 * (df['ip_changes'] > 10).astype(int) +
            np.random.normal(0, 0.1, num_records)
    )

    df['is_aml_risk'] = (risk_prob > 0.5).astype(int)

    # 添加一些噪声
    flip_indices = np.random.choice(num_records, size=int(num_records * 0.05), replace=False)
    df.loc[flip_indices, 'is_aml_risk'] = 1 - df.loc[flip_indices, 'is_aml_risk']

    return df


def save_sample_data(path):
    """生成并保存示例数据"""
    print("生成反洗钱预测数据...")
    df = generate_aml_data(100)

    # 保存为CSV
    df.to_csv(f'{path}/aml_data.csv', index=False)
    # 并保存为 Parquet
    df.to_parquet(f'{path}/aml_data.parquet', index=False)

    print(f"数据生成完成！共生成 {len(df)} 条记录")
    print(f"风险用户比例: {df.is_aml_risk.mean():.2%}")

    # 显示数据样本
    print("\n数据样本:")
    print(df.head())

    # 显示特征相关性
    print("\n特征与风险标签的相关性:")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlations = df[numeric_cols].corr()['is_aml_risk'].sort_values(ascending=False)
    print(correlations.head(10))


if __name__ == "__main__":
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)),"feature_repo","data")
    save_sample_data(path)