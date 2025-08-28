import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64

# -----------------------------
# Data Cleaning & Preparation
# -----------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing numeric values with median, categorical with mode."""
    for col in df.columns:
        if np.issubdtype(df[col].dtype, np.number):
            df[col] = df[col].fillna(df[col].median())
        else:
            if not df[col].mode().empty:
                df[col] = df[col].fillna(df[col].mode()[0])
            else:
                df[col] = df[col].fillna("Unknown")
    return df


def prepare_for_corr_generic(df: pd.DataFrame) -> pd.DataFrame:
    """Convert binary/small categorical columns to dummies, drop large text columns."""
    df = clean_data(df)
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns

    for col in categorical_cols:
        if df[col].nunique() <= 10:
            df = pd.get_dummies(df, columns=[col], drop_first=False)
        else:
            df = df.drop(columns=[col])
    return df

# -----------------------------
# EDA / Visualization
# -----------------------------
def generate_plots(df: pd.DataFrame) -> dict:
    """Generate basic plots and return them as base64 strings."""
    plots = {}

    # Prepare dataframe for correlation
    df_corr_ready = prepare_for_corr_generic(df)

    # Correlation heatmap
    corr = df_corr_ready.corr(numeric_only=True)

    if not corr.empty:  # only plot if something exists
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr, annot=True, cmap='coolwarm')
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        plt.close()
        buf.seek(0)
        plots['correlation_heatmap'] = base64.b64encode(buf.getvalue()).decode('utf-8')
    else:
        plots['correlation_heatmap'] = None  

        # Fallback: numeric distributions
        num_cols = df.select_dtypes(include=[np.number]).columns
        for col in num_cols[:3]:  # limit to 3 to avoid overload
            plt.figure()
            sns.histplot(df[col], kde=True)
            plt.title(f"Distribution of {col}")
            buf = io.BytesIO()
            plt.savefig(buf, format="png")
            plt.close()
            buf.seek(0)
            plots[f"hist_{col}"] = base64.b64encode(buf.getvalue()).decode('utf-8')

        # Fallback: categorical counts
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in cat_cols[:3]:
            plt.figure()
            df[col].value_counts().plot(kind="bar")
            plt.title(f"Counts of {col}")
            buf = io.BytesIO()
            plt.savefig(buf, format="png")
            plt.close()
            buf.seek(0)
            plots[f"bar_{col}"] = base64.b64encode(buf.getvalue()).decode('utf-8')

    return plots

# -----------------------------
# Descriptive Stats
# -----------------------------
def get_descriptive_stats(df: pd.DataFrame) -> dict:
    """Return descriptive statistics in dictionary format."""
    desc_stats = df.describe(include='all').to_dict()
    for col_stats in desc_stats.values():
        for k, v in col_stats.items():
            if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
                col_stats[k] = None
    return desc_stats
