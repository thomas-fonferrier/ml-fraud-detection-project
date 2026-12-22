import pandas as pd

from src.config import ROOT, load_config

INT_COLUMNS = [
    "IDAvisAutorisationCheque",
    "FlagImpaye",
    "CodeDecision",
    "VerifianceCPT1",
    "VerifianceCPT2",
    "VerifianceCPT3",
    "D2CB",
    "EcartNumCheq",
    "NbrMagasin3J",
    "Heure",
]

FLOAT_COLUMNS = [
    "Montant",
    "ScoringFP1",
    "ScoringFP2",
    "ScoringFP3",
    "TauxImpNb_RB",
    "TauxImpNB_CPM",
    "DiffDateTr1",
    "DiffDateTr2",
    "DiffDateTr3",
    "CA3TRetMtt",
    "CA3TR",
]


def to_number(column):
    """Convertit une colonne en nombres, même si les décimales utilisent une virgule."""
    text = column.astype(str).str.replace(",", ".", regex=False)
    return pd.to_numeric(text, errors="coerce")


def load_raw(config=None, use_zibzin=False):
    """Lit le fichier brut puis encode les colonnes."""
    if config is None:
        config = load_config()

    path = ROOT / config["data"]["raw_path"]
    df = pd.read_csv(path, sep=config["data"]["sep"], dtype=str)
    return encode_dataframe(df, config, use_zibzin=use_zibzin)


def encode_dataframe(df, config=None, use_zibzin=False):
    """Nettoie le tableau et convertit chaque colonne dans un type utilisable en ML.

    use_zibzin : si True, ajoute ZIBZIN_freq, le nombre de transactions
    du même identifiant bancaire. L'identifiant brut reste inutilisable tel quel.
    """
    if config is None:
        config = load_config()

    target = config["data"]["target"]
    date_col = config["data"]["date_col"]

    df = df.copy()

    # Le fichier contient une 2e ligne d'en-tête et des doublons exacts
    df = df[df[target] != target]
    df = df.drop_duplicates()

    df[date_col] = pd.to_datetime(df[date_col])

    for col in INT_COLUMNS:
        df[col] = to_number(df[col]).astype(int)

    for col in FLOAT_COLUMNS:
        df[col] = to_number(df[col]).astype(float)

    # Variables numériques dérivées de la date et de l'heure
    df["Mois"] = df[date_col].dt.month
    df["JourSemaine"] = df[date_col].dt.dayofweek
    df["HeureJour"] = df["Heure"] // 3600

    if use_zibzin:
        # Fréquence d'apparition de chaque compte : variable numérique dérivée de ZIBZIN
        df["ZIBZIN_freq"] = df.groupby("ZIBZIN")["ZIBZIN"].transform("count")

    return df.reset_index(drop=True)


def temporal_split(df, config=None):
    """Sépare les données selon les dates du sujet : train / validation / test."""
    if config is None:
        config = load_config()

    date_col = config["data"]["date_col"]
    dates = df[date_col]

    train = df[(dates >= "2017-02-01") & (dates < "2017-08-01")]
    val = df[(dates >= "2017-08-01") & (dates < "2017-09-01")]
    test = df[(dates >= "2017-09-01") & (dates < "2017-12-01")]
    return train, val, test


def make_xy(df, config=None):
    """Sépare les features X et la cible y, sans les colonnes interdites."""
    if config is None:
        config = load_config()

    target = config["data"]["target"]
    date_col = config["data"]["date_col"]
    drop_cols = config["data"]["drop_cols"] + [target, date_col]

    X = df.drop(columns=drop_cols)
    y = df[target]
    return X, y
