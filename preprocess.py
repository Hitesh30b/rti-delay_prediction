import pandas as pd
from sklearn.preprocessing import LabelEncoder

INDIAN_HOLIDAYS = {(1,26),(8,15),(10,2),(1,1),(12,25),(11,14),(11,1)}
FESTIVAL_MONTHS = {10, 11, 1, 3}

FEATURES = [
    'department', 'case_type', 'priority_level', 'staff_available',
    'filing_month', 'filing_weekday', 'filing_quarter',
    'is_weekend', 'is_holiday', 'is_near_holiday',
    'festival_season', 'quarter_end',
    'dept_delay_rate', 'case_delay_rate', 'dept_case_delay_rate',
]


def preprocess_data(df, is_train=True, encoders=None, maps=None):
    """
    Preprocess RTI dataset.

    Train : is_train=True  — fits encoders/maps on df, returns them.
    Test  : is_train=False — pass encoders & maps returned from train call.

    Returns: X (DataFrame), y (Series), encoders (dict), maps (dict)
    """
    df = df.copy()

    # ── clean target ──────────────────────────────────────────────────────────
    df['Delay_Status'] = df['Delay_Status'].replace(
        'DelayedMicrosoft.QuickAction.MobileHotspot', 'Delayed'
    )

    # ── date features (no leakage — calendar info only) ───────────────────────
    dt = pd.to_datetime(df['filing_date'])
    df['filing_month']    = dt.dt.month
    df['filing_weekday']  = dt.dt.weekday
    df['filing_quarter']  = dt.dt.quarter
    df['is_weekend']      = (dt.dt.weekday >= 5).astype(int)
    df['festival_season'] = dt.dt.month.isin(FESTIVAL_MONTHS).astype(int)
    df['quarter_end']     = (dt.dt.month.isin([3,6,9,12]) & (dt.dt.day >= 25)).astype(int)
    df['is_holiday']      = dt.apply(lambda d: int((d.month, d.day) in INDIAN_HOLIDAYS))
    df['is_near_holiday'] = dt.apply(
        lambda d: int(any(abs((d - pd.Timestamp(d.year, m, day)).days) <= 3
                         for m, day in INDIAN_HOLIDAYS))
    )

    # ── label-encode categoricals ─────────────────────────────────────────────
    cat_cols = ['department', 'case_type', 'priority_level']
    if is_train:
        encoders = {col: LabelEncoder().fit(df[col]) for col in cat_cols}
        encoders['status'] = LabelEncoder().fit(df['Delay_Status'])

    for col in cat_cols:
        df[col] = encoders[col].transform(df[col])

    y = encoders['status'].transform(df['Delay_Status'])

    # ── target encoding (maps built from train only, applied to both splits) ──
    if is_train:
        tmp = df.assign(y=y)
        maps = {
            'global':    float(y.mean()),
            'dept':      tmp.groupby('department')['y'].mean().to_dict(),
            'case':      tmp.groupby('case_type')['y'].mean().to_dict(),
            'dept_case': tmp.groupby(['department','case_type'])['y'].mean().to_dict(),
        }

    gr = maps['global']
    df['dept_delay_rate']      = df['department'].map(maps['dept']).fillna(gr)
    df['case_delay_rate']      = df['case_type'].map(maps['case']).fillna(gr)
    df['dept_case_delay_rate'] = (
        pd.Series(
            [maps['dept_case'].get((d, c), gr)
             for d, c in zip(df['department'], df['case_type'])],
            index=df.index
        )
    )

    return df[FEATURES], pd.Series(y, index=df.index), encoders, maps