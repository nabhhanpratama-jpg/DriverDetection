import pandas as pd


def to_model_input(values, features):
    return pd.DataFrame([[values[f] for f in features]], columns=features)
