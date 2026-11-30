import polars as pl

MIN_SHARE = 0.001
VEHICLE_AGE_MAP = {"< 1 Year": 0, "1-2 Year": 1, "> 2 Years": 2}

# fit_keep_lists(...)     ← paste from 02_features, then add the int conversion inside it:
def fit_keep_lists(df, cols, min_share=MIN_SHARE):
    min_n = min_share * df.height
    keep = {}
    for col in cols:
        counts = df.group_by(col).agg(pl.len().alias("n"))
        keep[col] = sorted(int(c) for c in counts.filter(pl.col("n") >= min_n)[col].to_list())
    return keep

# encode_simple(...) 
def encode_simple(df):
    return (
        df.drop(["id", "Vintage"],strict=False)
          .with_columns(
              (pl.col("Gender") == "Male").cast(pl.Int8).alias("Gender"),
              (pl.col("Vehicle_Damage") == "Yes").cast(pl.Int8).alias("Vehicle_Damage"),
              pl.col("Vehicle_Age").replace_strict(VEHICLE_AGE_MAP).alias("Vehicle_Age"),
          )
    )

# encode_categories(...)  
def encode_categories(df, keep):
    exprs = []
    for col, codes in keep.items():
        labels = [str(c) for c in codes] + ["Other"]
        code_int = pl.col(col).cast(pl.Int64)
        exprs.append(
            pl.when(code_int.is_in(codes))
              .then(code_int.cast(pl.String))
              .otherwise(pl.lit("Other"))
              .cast(pl.Enum(labels))
              .alias(col)
        )
    return df.with_columns(exprs)