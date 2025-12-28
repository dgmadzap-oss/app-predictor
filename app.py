import streamlit as st
import pandas as pd
import joblib

# --- CONFIGURACIÓN DE LA PÁGINA ---
st.set_page_config(page_title="Predicción de Créditos", page_icon="🏦")

# --- 1. CARGAR EL MODELO ---
@st.cache_resource
def cargar_modelo():
    try:
        # Cargamos tu modelo entrenado
        return joblib.load('mi_modelo_final.pkl')
    except FileNotFoundError:
        return None

modelo = cargar_modelo()

# --- INTERFAZ VISUAL ---
st.title("🏦 Evaluador de Créditos IA")
st.markdown("""
Sube el archivo `.csv` de los nuevos clientes. 
El sistema limpiará los datos y te dirá quién aprueba.
""")

# Advertencia si no hay modelo
if modelo is None:
    st.error("⚠️ Error: No encuentro el archivo 'mi_modelo_final.pkl'. Asegúrate de subirlo junto con este código.")
    st.stop()

# --- 2. SUBIR ARCHIVO ---
archivo = st.file_uploader("Cargar archivo CSV", type=['csv'])

if archivo is not None:
    # Leemos el CSV
    df = pd.read_csv(archivo)
    st.write("Vista previa de los datos cargados:", df.head(3))

    if st.button("🔍 Evaluar Solicitudes"):
        with st.spinner('Procesando datos...'):
            try:
                # --- 3. LÓGICA DE LIMPIEZA (Igual a tu Notebook) ---
                df_clean = df.copy()

                # A. Quitar espacios en nombres de columnas
                df_clean.columns = df_clean.columns.str.strip()

                # B. Quitar espacios en datos de texto
                cols_texto = df_clean.select_dtypes(include=['object']).columns
                for col in cols_texto:
                    df_clean[col] = df_clean[col].str.strip()

                # C. Convertir Texto a Números (Tus diccionarios exactos)
                map_edu = {'Graduate': 1, 'Not Graduate': 0}
                map_emp = {'Yes': 1, 'No': 0}

                if 'education' in df_clean.columns:
                    df_clean['education'] = df_clean['education'].map(map_edu)
                if 'self_employed' in df_clean.columns:
                    df_clean['self_employed'] = df_clean['self_employed'].map(map_emp)

                # D. Seleccionar las 9 columnas exactas
                cols_necesarias = [
                    'no_of_dependents', 'education', 'self_employed', 
                    'loan_amount', 'loan_term', 'cibil_score', 
                    'residential_assets_value', 'commercial_assets_value', 
                    'bank_asset_value'
                ]

                # Validar que existan las columnas
                faltantes = [c for c in cols_necesarias if c not in df_clean.columns]
                if faltantes:
                    st.error(f"❌ El archivo no tiene las columnas correctas. Faltan: {faltantes}")
                else:
                    # Filtramos solo lo que el modelo necesita
                    X = df_clean[cols_necesarias]
                    
                    # Rellenar nulos por seguridad (si el mapeo falló en alguna fila)
                    X = X.fillna(0)

                    # --- 4. PREDICCIÓN ---
                    predicciones = modelo.predict(X)

                    # Crear tabla de resultados
                    df_resultado = df.copy()
                    df_resultado['Predicción'] = predicciones
                    df_resultado['Estado'] = df_resultado['Predicción'].map({1: '✅ APROBADO', 0: '❌ RECHAZADO'})

                    # --- 5. MOSTRAR RESULTADOS ---
                    st.success("¡Análisis completado!")
                    
                    # Métricas
                    col1, col2 = st.columns(2)
                    col1.metric("Total Solicitudes", len(df_resultado))
                    col2.metric("Aprobados", int(df_resultado['Predicción'].sum()))

                    # Tabla final
                    st.dataframe(df_resultado)

                    # Botón para descargar
                    csv_final = df_resultado.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="💾 Descargar Reporte en Excel/CSV",
                        data=csv_final,
                        file_name="reporte_creditos.csv",
                        mime="text/csv"
                    )

            except Exception as e:
                st.error(f"Ocurrió un error al procesar: {str(e)}")