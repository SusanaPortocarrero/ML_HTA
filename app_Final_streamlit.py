# Debe direccionar VS Code a la carpeta con los archivos:
# 1.- Archivo
# 2.- Abrir carpeta. Debe dar click en la carpeta que contiene los archivos de interés
#3.- A la izquierda, en el explorador deberá poder visualizar todos los archivos
#------------------------------------------------------------------------------------------------

# CÓDIGO STREAMLIT
# Ir a:   Ver/Terminal
# Crea un ambiente virtual (puedes usar otro nombre en lugar de 'venv'): coloca este código
#   python -m venv venv

#---------------------------------------------------------------------------------------
# Luego de crear el ambiente virtual, lo activas
#   .\venv\Scripts\activate   # En Windows
#---------------------------------------------------------------------------------------

#--------------------------------------------------------------------------------------------
# Cuando vuelva a iniciar sesión, debe volver a activar el ambiente virtual, ya no lo debe crear.
# En este caso debes abrir la carpeta con los archivos del caso.
#---------------------------------------------------------------------------------------------

# Instala la versión específica de scikit-learn
#   pip install scikit-learn==1.2.2
# Instala otras dependencias, incluyendo Streamlit
#  pip install streamlit pandas joblib
#-------------------------------------------------------------------------------------------------
# Desde la segunda vez: hacer:
# Si da error, debes ir a PowerShell de Window y:
#      Get-ExecutionPolicy                           Si es Restricted; ejecuta
#      Set-ExecutionPolicy RemoteSigned              Colocar Sí
# En consola de VSC:  .\venv\Scripts\activate

import streamlit as st
import pandas as pd
import numpy as np
from joblib import load

# ------------------------- Configuración ------------------------------
st.set_page_config(page_title="Modelos ML - Salud", layout="wide")

# ------------------------- Cargar modelos ------------------------------
clf = load('modelo_rfchurn_tunning.joblib')
regressor = load('Modelopipeline.joblib')

# ------------------------- Inicializar estado ------------------------------
def init_state():
    defaults = {
        "edad": 0,
        "sexo": 1,
        "educacion": 1,
        "autoident": 1,
        "riqueza": 1,
        "region": 1,
        "peso": 0.0,
        "talla": 0.0,
        "frutas": 0,
        "diabetes": 0,
        "obesidad": 0,
        "exceso_peso": 0
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ------------------------- Reset ------------------------------
def reset_inputs():
    for k in st.session_state.keys():
        if isinstance(st.session_state[k], int):
            st.session_state[k] = 0
        else:
            st.session_state[k] = 0.0
    st.rerun()

# ------------------------- Sidebar ------------------------------
st.sidebar.title("📋 Datos del paciente")

edad = st.sidebar.number_input("Edad", min_value=0, key="edad")

sexo = st.sidebar.selectbox(
    "Sexo",
    [1, 2],
    format_func=lambda x: "Hombre" if x == 1 else "Mujer",
    key="sexo"
)

educacion = st.sidebar.selectbox(
    "Nivel educativo",
    [1, 2, 3],
    format_func=lambda x: {
        1: "Hasta primaria",
        2: "Secundaria",
        3: "Superior"
    }[x],
    key="educacion"
)

autoident = st.sidebar.selectbox(
    "Autoidentificación",
    [1, 2, 3, 4, 5],
    format_func=lambda x: {
        1: "Nativo",
        2: "Afro descendiente",
        3: "Blanco",
        4: "Mestizo",
        5: "Otro / No sabe"
    }[x],
    key="autoident"
)

riqueza = st.sidebar.selectbox(
    "Nivel de riqueza",
    [1, 2, 3, 4, 5],
    format_func=lambda x: {
        1: "Los más pobres",
        2: "Pobre",
        3: "Medio",
        4: "Rico",
        5: "Más rico"
    }[x],
    key="riqueza"
)

region = st.sidebar.selectbox(
    "Región",
    [1, 2, 3, 4],
    format_func=lambda x: {
        1: "Lima Metropolitana",
        2: "Resto Costa",
        3: "Sierra",
        4: "Selva"
    }[x],
    key="region"
)

peso = st.sidebar.number_input("Peso (kg)", min_value=0.0, key="peso")
talla = st.sidebar.number_input("Talla (cm)", min_value=0.0, key="talla")

frutas = st.sidebar.number_input(
    "Porciones de frutas y verduras semanales",
    min_value=0,
    key="frutas"
)

diabetes = st.sidebar.selectbox(
    "¿Tiene diabetes?",
    [0, 1],
    format_func=lambda x: "No" if x == 0 else "Sí",
    key="diabetes"
)

obesidad = st.sidebar.selectbox(
    "¿Presenta obesidad?",
    [0, 1],
    format_func=lambda x: "No" if x == 0 else "Sí",
    key="obesidad"
)

exceso_peso = st.sidebar.selectbox(
    "¿Tiene exceso de peso?",
    [0, 1],
    format_func=lambda x: "No" if x == 0 else "Sí",
    key="exceso_peso"
)

# ------------------------- Botón Reset ------------------------------
st.sidebar.markdown("---")
if st.sidebar.button("🔄 Nuevo paciente (Resetear)"):
    reset_inputs()

# ------------------------- DataFrame ------------------------------
df = pd.DataFrame({
    'EDAD': [edad],
    'QSSEXO': [sexo],
    'educacion': [educacion],
    'AUTOIDENTIFICACION': [autoident],
    'RIQUEZA': [riqueza],
    'SHREGION': [region],
    'diabetes': [diabetes],
    'obesidad': [obesidad],
    'exceso_peso': [exceso_peso],
    'peso': [peso],
    'talla': [talla],
    'porciones_frutas': [frutas]
})

# ------------------------- Título ------------------------------
st.title("Sistema Predictivo de Hipertensión")
##st.header("**Clasificación de riesgo y estimación de presión arterial sistólica mediante Machine Learning**")
st.markdown("**Predicción basada en características sociodemográficas y de salud de la Encuesta ENDES**")
st.info("Curso: Machine Learning en producción - Despliegue web")
#st.markdown("---")

# ------------------------- Tabs ------------------------------
tab1, tab2, tab3 = st.tabs(["🔵 Clasificación", "🟢 Regresión", "📊 Resumen"])

st.markdown("""
<style>
button[data-baseweb="tab"] {
    font-size: 24px !important;
    font-weight: bold;
    padding: 10px;
}

button[data-baseweb="tab"][aria-selected="true"] {
    font-size: 26px !important;
    color: white!important;
    background-color: #607c8a !important;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# Mostrar inputs (opcional, útil en tesis)
st.write("Datos ingresados:")
st.write(df)

# =========================================================
# 🔵 CLASIFICACIÓN
# =========================================================
with tab1:

    st.header("Predicción de Hipertensión")

    if st.button("Predecir Clasificación"):

        probs = clf.predict_proba(df)[0]
        pred = np.argmax(probs)

        if pred == 0:
            st.success("No presenta riesgo de hipertensión")
        else:
            st.error("Presenta riesgo de hipertensión")

        st.metric("Probabilidad de riesgo", f"{probs[1]:.2%}")
        st.progress(float(probs[1]))

# =========================================================
# 🟢 REGRESIÓN
# =========================================================
with tab2:

    st.header("Predicción de Presión Arterial Sistólica")

    if st.button("Predecir Regresión"):

        if talla == 0:
            st.error("La talla no puede ser 0")
        else:
            pred = regressor.predict(df)[0]

            st.metric("Presión estimada", f"{pred:.2f} mmHg")

            if pred < 120:
                st.success("Presión normal")
            elif pred < 140:
                st.warning("Presión elevada")
            else:
                st.error("Hipertensión")

# =========================================================
# 📊 RESUMEN
# =========================================================
with tab3:

    st.header("Análisis combinado")

    if st.button("Ejecutar ambos modelos"):

        if talla == 0:
            st.error("La talla no puede ser 0")
        else:
            probs = clf.predict_proba(df)[0]
            pred_clf = np.argmax(probs)
            pred_reg = regressor.predict(df)[0]

            st.write("Riesgo:", "Sí" if pred_clf == 1 else "No")
            st.write(f"Probabilidad: {probs[1]:.2%}")
            st.write(f"Presión: {pred_reg:.2f} mmHg")

            st.markdown("---")

            if pred_clf == 1 and pred_reg >= 140:
                st.error("Alto riesgo confirmado de hipertensión")
            elif pred_clf == 1:
                st.warning("Riesgo potencial")
            elif pred_reg >= 140:
                st.warning("Presión elevada")
            else:
                st.success("Sin evidencia de hipertensión")



    
# streamlit run app_Final_streamlit.py       en la consola


#pip freeze > requirements.txt
# genera el archivo requirements para el despliegue web.

