"""BioObserva IA — Plataforma de ciencia ciudadana para observación y validación de biodiversidad.

Ejecutar:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="BioObserva IA", page_icon="🦜", layout="wide")

pages = {
    "Plataforma": [
        st.Page("views/inicio.py", title="Inicio", icon=":material/home:", default=True),
        st.Page("views/registrar.py", title="Registrar observación", icon=":material/add_a_photo:"),
        st.Page("views/validacion.py", title="Validación experta", icon=":material/fact_check:"),
        st.Page("views/exploracion.py", title="Exploración de datos", icon=":material/map:"),
        st.Page("views/reportes.py", title="Reportes", icon=":material/description:"),
    ],
    "Motor de IA": [
        st.Page("views/modelo_especies.py", title="Clasificación de especies", icon=":material/pets:"),
        st.Page("views/modelo_calidad.py", title="Control de calidad", icon=":material/verified:"),
        st.Page("views/pruebas.py", title="Pruebas estadísticas", icon=":material/functions:"),
        st.Page("views/metodologia.py", title="Metodología", icon=":material/menu_book:"),
    ],
}
st.navigation(pages).run()
