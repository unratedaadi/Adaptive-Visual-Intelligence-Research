import pandas as pd

def geographic_split(manifest, region_col="region", date_col="date", train_regions=(), test_regions=()):
    """Partition by whole region; date split remains explicit for within-region studies."""
    df = pd.read_csv(manifest)
    if set(train_regions) & set(test_regions): raise ValueError("Train and test regions overlap")
    return df[df[region_col].isin(train_regions)].copy(), df[df[region_col].isin(test_regions)].copy()

