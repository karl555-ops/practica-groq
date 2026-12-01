from pathlib import Path
import os
import joblib
import pandas as pd
import streamlit as st
from groq import Groq

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modelo_riesgo.pkl"
FEATURES = ["asistencia", "promedio", "horas_estudio"]

st.set_page_config(page_title="Evaluador de Riesgo Académico", page_icon="⚡", layout="centered")

@st.cache_resource
def cargar_modelo():
    return joblib.load(MODEL_PATH)

st.title("⚡ Evaluador predictivo de riesgo académico")
st.write("El clasificador estima el riesgo y Groq puede generar una orientación de apoyo basada en esos indicadores.")

if not MODEL_PATH.exists():
    st.error("No se encontró modelo_riesgo.pkl. Ejecuta primero: python entrenar.py")
    st.stop()
modelo = cargar_modelo()

with st.sidebar:
    st.header("Datos del estudiante")
    asistencia = st.slider("Asistencia (%)", 0, 100, 80)
    promedio = st.number_input("Promedio (0 a 10)", min_value=0.0, max_value=10.0, value=7.5, step=0.1)
    horas_estudio = st.slider("Horas de estudio semanales", 0, 30, 8)

def clave_groq():
    try:
        clave = st.secrets.get("GROQ_API_KEY")
    except Exception:
        clave = None
    return clave or os.getenv("GROQ_API_KEY")

if st.button("Evaluar estudiante", type="primary"):
    entrada = pd.DataFrame([[asistencia, promedio, horas_estudio]], columns=FEATURES)
    prediccion = int(modelo.predict(entrada)[0])
    probabilidades = modelo.predict_proba(entrada)[0]
    indice_riesgo = list(modelo.classes_).index(1)
    prob_riesgo = float(probabilidades[indice_riesgo]) * 100
    estado = "ALTO RIESGO ACADÉMICO" if prediccion == 1 else "BAJO RIESGO ACADÉMICO"

    st.subheader("Diagnóstico del modelo")
    if prediccion == 1:
        st.error(f"⚠️ Riesgo alto de deserción (probabilidad estimada: {prob_riesgo:.1f}%).")
    else:
        st.success(f"✅ Bajo riesgo académico (probabilidad estimada de riesgo: {prob_riesgo:.1f}%).")
    st.caption("Estimación experimental basada únicamente en el pequeño conjunto de práctica; no debe usarse para decisiones reales sobre estudiantes.")

    st.subheader("Plan de tutoría automatizado")
    api_key = clave_groq()
    if not api_key:
        st.info("Para generar el plan, configura GROQ_API_KEY en .streamlit/secrets.toml o como variable de entorno. La predicción local ya está disponible.")
    else:
        try:
            cliente = Groq(api_key=api_key)
            disponibles = [m.id for m in cliente.models.list().data
                           if not any(x in m.id.lower() for x in ("whisper", "guard", "tts", "playai", "embed"))]
            if not disponibles:
                st.error("La cuenta no devolvió modelos de chat disponibles.")
            else:
                activo = next((m for m in disponibles if "llama" in m.lower()), disponibles[0])
                prompt = f"Estudiante: asistencia {asistencia}%, promedio {promedio}/10, estudio {horas_estudio} horas/semana. Diagnóstico de un modelo experimental: {estado}. Explica brevemente los indicadores y propone tres acciones concretas, respetuosas y aplicables. No presentes la predicción como certeza ni como diagnóstico profesional."
                respuesta = cliente.chat.completions.create(
                    model=activo,
                    messages=[
                        {"role": "system", "content": "Eres un tutor académico universitario, motivador y cuidadoso con la incertidumbre."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.7,
                    max_tokens=700,
                )
                st.caption(f"Modelo Groq: {activo}")
                st.markdown(respuesta.choices[0].message.content)
        except Exception as exc:
            st.error(f"No se pudo consultar Groq: {exc}")
