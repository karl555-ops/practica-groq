from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "alumnos.csv"
MODEL_PATH = BASE_DIR / "modelo_riesgo.pkl"
FEATURES = ["asistencia", "promedio", "horas_estudio"]
REQUIRED = FEATURES + ["riesgo"]


def cargar_csv(path: Path) -> pd.DataFrame:
    """Lee el CSV normal y recupera el caso de una sola columna entrecomillada."""
    df = pd.read_csv(path, sep=",")
    if len(df.columns) == 1 and "," in str(df.columns[0]):
        import csv
        rows = []
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            for line in source:
                line = line.strip()
                if line.startswith('"') and line.endswith('"'):
                    line = line[1:-1].replace('""', '"')
                rows.append(next(csv.reader([line], delimiter=",")))
        df = pd.DataFrame(rows[1:], columns=rows[0])
    df.columns = df.columns.astype(str).str.strip().str.lower()
    faltantes = sorted(set(REQUIRED) - set(df.columns))
    if faltantes:
        raise ValueError(f"Faltan columnas requeridas: {faltantes}")
    for col in REQUIRED:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    antes = len(df)
    df = df.dropna(subset=REQUIRED)
    if len(df) < antes:
        print(f"🧹 Se descartaron {antes - len(df)} filas incompletas o no numéricas.")
    if df["riesgo"].nunique() < 2:
        raise ValueError("La columna 'riesgo' debe contener ambas clases (0 y 1).")
    if not set(df["riesgo"].unique()).issubset({0, 1}):
        raise ValueError("La etiqueta 'riesgo' solo puede contener 0 o 1.")
    return df


def main() -> None:
    print("📂 Cargando alumnos.csv...")
    df = cargar_csv(CSV_PATH)
    print(f"✅ {len(df)} registros; columnas: {df.columns.tolist()}")
    X, y = df[FEATURES], df["riesgo"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    modelo = RandomForestClassifier(n_estimators=100, random_state=42)
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    print(f"📈 Exactitud de referencia en prueba: {accuracy_score(y_test, pred):.2%}")
    print(classification_report(y_test, pred, zero_division=0))
    joblib.dump(modelo, MODEL_PATH)
    print(f"✅ Modelo exportado: {MODEL_PATH.name}")


if __name__ == "__main__":
    main()

