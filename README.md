# Práctica: modelo predictivo con CSV y Groq

Proyecto resuelto con el dataset indicado en la práctica. Incluye entrenamiento de Random Forest, interfaz Streamlit, conexión opcional a Groq y respuestas de reflexión.

## Ejecutar en local

1. Instala Python y crea un entorno virtual.
2. Instala dependencias: `python -m pip install -r requirements.txt`.
3. Genera el modelo: `python entrenar.py`.
4. Inicia la interfaz: `python -m streamlit run app.py`.
5. Para habilitar la asesoría Groq, copia `.streamlit/secrets.toml.example` a `.streamlit/secrets.toml` y coloca tu clave. También se acepta la variable de entorno `GROQ_API_KEY`. La clave no debe subirse a GitHub.

## Respuestas de reflexión

1. **¿Por qué predice sin `if/else` manuales?** El Random Forest aprende patrones estadísticos de los ejemplos etiquetados. Combina muchos árboles que separan los datos según las variables y votan por una clase; el programa aplica esos patrones aprendidos a un alumno nuevo.

2. **¿Por qué usar `dropna()`?** Los valores ausentes pueden impedir el entrenamiento o hacer que el algoritmo no pueda calcular divisiones. Al eliminar filas incompletas se entrega al modelo un conjunto consistente. En un proyecto real conviene evaluar imputación y medir cuántos datos se pierden.

3. **¿Por qué no vuelve a entrenar la app?** El entrenamiento se ejecuta una vez y `joblib` guarda los parámetros aprendidos en `modelo_riesgo.pkl`. La aplicación carga ese artefacto y lo reutiliza para predecir; solo se vuelve a entrenar cuando se actualizan los datos o el modelo.

4. **¿Qué hace scikit-learn y qué hace Groq?** Scikit-learn realiza la clasificación numérica y estima probabilidades a partir de las variables. Groq recibe el contexto y genera una explicación y sugerencias en lenguaje natural; no calcula ni reemplaza la predicción del clasificador.

## Nota sobre los datos

El archivo tiene 20 registros de ejemplo provistos por la guía y sirve para demostrar el flujo técnico. Es un conjunto muy pequeño, así que el resultado no es una evaluación validada ni apta para decisiones reales sobre estudiantes.

## Despliegue

Sube el proyecto a un repositorio propio y configúralo en Streamlit Community Cloud. Conserva `alumnos.csv` y el modelo generado; configura `GROQ_API_KEY` en Secrets de la app. El modelo puede regenerarse con `python entrenar.py`.
