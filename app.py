"""
Dashboard Analítico - Distribuidora DB Limpia
Predicción de Método de Pago (Contado vs Crédito)
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px

# ===========================================================================
# 1. CONFIGURACIÓN DE LA PÁGINA Y CSS
# ===========================================================================
st.set_page_config(page_title="DB Limpia | Riesgo Crediticio", page_icon="🧼", layout="wide")

st.markdown("""
<style>
    .main-header { font-size: 2.5rem; color: #0f172a; font-weight: 700; margin-bottom: 0px; }
    .sub-header { font-size: 1.2rem; color: #64748b; margin-bottom: 20px; }
    .kpi-card { background-color: #f8fafc; border-left: 5px solid #2ecc71; padding: 15px; border-radius: 5px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
</style>
""", unsafe_allow_html=True)

# ===========================================================================
# 2. CARGA DEL MODELO Y DATOS
# ===========================================================================
@st.cache_resource
def cargar_modelo():
    try:
        data = joblib.load('modelo_clasificacion_metodo_pago.pkl')
        return data["modelo"], data["clases"], data["features"]
    except Exception as e:
        st.error(f"Error cargando el modelo: {e}")
        return None, None, None

modelo, clases, features = cargar_modelo()

# Colores semánticos
COLOR_CONTADO = "#2ecc71" # Verde
COLOR_CREDITO = "#e74c3c" # Rojo

# ===========================================================================
# 3. BARRA LATERAL (SIDEBAR) - NAVEGACIÓN
# ===========================================================================
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2761/2761107.png", width=80)
st.sidebar.title("Navegación")
modulo = st.sidebar.radio("Seleccione un Módulo:", 
    ["1. Predicción Individual", "2. Análisis por Lote (CSV)", "3. Análisis del Modelo", "4. Escenarios What-If"]
)

st.sidebar.markdown("---")
st.sidebar.caption("Distribuidora DB Limpia © 2026")
st.sidebar.caption("Motor: Random Forest Classifier")

if not modelo:
    st.stop()

# ===========================================================================
# MÓDULO 1: PREDICCIÓN INDIVIDUAL
# ===========================================================================
if modulo == "1. Predicción Individual":
    st.markdown('<p class="main-header">🧼 Predicción de Método de Pago</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Auditoría en tiempo real de transacciones comerciales</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Parámetros de la Factura")
        cantidad = st.number_input("📦 Cantidad de artículos", min_value=1, max_value=1000, value=25, step=1)
        costo = st.number_input("💰 Costo Unitario ($)", min_value=0.1, max_value=500.0, value=15.5)
        precio = st.number_input("🏷️ Precio de Venta ($)", min_value=0.1, max_value=600.0, value=22.0)
        subtotal_calc = round(cantidad * precio, 2)
        subtotal = st.number_input("📉 Subtotal Total ($)", min_value=0.1, max_value=100000.0, value=subtotal_calc)
        
        ejecutar = st.button("🔮 Clasificar Transacción", type="primary", use_container_width=True)

    with col2:
        if ejecutar:
            # Preparar datos
            X_input = pd.DataFrame([[cantidad, precio, costo, subtotal]], columns=features)
            
            # Predicción
            pred_idx = modelo.predict(X_input)[0]
            probabilidades = modelo.predict_proba(X_input)[0]
            clase_predicha = clases[pred_idx]
            confianza = probabilidades[pred_idx]
            
            color_gauge = COLOR_CREDITO if clase_predicha == "Crédito" else COLOR_CONTADO
            
            # 1. Gráfico Gauge (Medidor)
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = confianza * 100,
                title = {'text': f"Predicción: {clase_predicha}", 'font': {'size': 24}},
                number = {'suffix': "%"},
                gauge = {
                    'axis': {'range': [0, 100]},
                    'bar': {'color': color_gauge},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 80], 'color': "gray"}
                    ]
                }
            ))
            fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_gauge, use_container_width=True)
            
            # 2. Recomendaciones de Negocio
            st.subheader("💡 Acción Comercial Sugerida")
            if clase_predicha == "Crédito":
                st.warning("**Riesgo de Cartera:** La transacción muestra patrones de crédito. Solicite firma de pagaré y valide el límite de crédito del cliente.")
            else:
                st.success("**Operación Líquida:** Patrón de compra al contado detectado. Proceda con el cobro en caja y aplique el descuento por liquidez si aplica.")

# ===========================================================================
# MÓDULO 2: ANÁLISIS POR LOTE (BATCH)
# ===========================================================================
elif modulo == "2. Análisis por Lote (CSV)":
    st.markdown('<p class="main-header">📂 Procesamiento Masivo de Facturas</p>', unsafe_allow_html=True)
    st.write("Suba el archivo histórico de transacciones (ej. `master_analytics_distribuidora.csv`).")
    
    archivo = st.file_uploader("Cargar CSV Maestro de transacciones", type=["csv"])
    
    if archivo:
        # 1. Leer el CSV asumiendo que viene separado por punto y coma (;) como en tu archivo original
        df_completo = pd.read_csv(archivo, sep=";")
        
        # 2. Verificar si las columnas necesarias existen en el dataset crudo
        if all(col in df_completo.columns for col in features):
            with st.spinner("Limpiando y procesando transacciones..."):
                
                # 3. Extraer solo las características que el modelo entiende
                X_batch = df_completo[features]
                
                # 4. Hacer la predicción
                predicciones = modelo.predict(X_batch)
                probs = modelo.predict_proba(X_batch).max(axis=1)
                
                # 5. Anexar los resultados al DataFrame original para no perder el contexto (nombre, fecha, etc.)
                df_completo['Prediccion_Metodo'] = [clases[i] for i in predicciones]
                df_completo['Confianza_%'] = (probs * 100).round(2)
                
                # KPIs
                total_transacciones = len(df_completo)
                total_credito = len(df_completo[df_completo['Prediccion_Metodo'] == 'Crédito'])
                total_contado = total_transacciones - total_credito
                
                kpi1, kpi2, kpi3 = st.columns(3)
                kpi1.markdown(f'<div class="kpi-card">Total Registros Procesados<br><h2>{total_transacciones}</h2></div>', unsafe_allow_html=True)
                kpi2.markdown(f'<div class="kpi-card" style="border-left-color: {COLOR_CREDITO}">Proyección Crédito<br><h2>{total_credito}</h2></div>', unsafe_allow_html=True)
                kpi3.markdown(f'<div class="kpi-card" style="border-left-color: {COLOR_CONTADO}">Proyección Contado<br><h2>{total_contado}</h2></div>', unsafe_allow_html=True)
                
                st.write("---")
                col_chart1, col_chart2 = st.columns(2)
                
                # Gráfico Donut
                fig_donut = px.pie(df_completo, names='Prediccion_Metodo', title='Distribución de Cartera Proyectada', hole=0.4,
                                   color='Prediccion_Metodo', color_discrete_map={'Crédito': COLOR_CREDITO, 'Contado': COLOR_CONTADO})
                col_chart1.plotly_chart(fig_donut, use_container_width=True)
                
                # Gráfico Histograma Confianza
                fig_hist = px.histogram(df_completo, x='Confianza_%', color='Prediccion_Metodo', barmode='overlay',
                                        title='Distribución de Confianza Algorítmica',
                                        color_discrete_map={'Crédito': COLOR_CREDITO, 'Contado': COLOR_CONTADO})
                col_chart2.plotly_chart(fig_hist, use_container_width=True)
                
                # Tabla exportable: Mostrar las columnas más relevantes (ID, Cliente, Producto, etc. + Predicción)
                st.subheader("📋 Detalle de Predicciones")
                # Intentamos mostrar columnas útiles para el negocio, si existen.
                columnas_mostrar = ['codigoFactura', 'fecha', 'nombre_cliente', 'subtotal', 'Prediccion_Metodo', 'Confianza_%']
                columnas_validas = [col for col in columnas_mostrar if col in df_completo.columns]
                
                st.dataframe(df_completo[columnas_validas] if columnas_validas else df_completo, use_container_width=True)
                
                # Exportar CSV completo con las nuevas predicciones
                csv_export = df_completo.to_csv(index=False, sep=";").encode('utf-8')
                st.download_button("📥 Descargar Maestro con Predicciones (CSV)", csv_export, "master_con_predicciones.csv", "text/csv")
        else:
            st.error(f"El archivo debe contener al menos estas columnas operativas: {features}. Revise el formato.")

# ===========================================================================
# MÓDULO 3: ANÁLISIS DEL MODELO
# ===========================================================================
elif modulo == "3. Análisis del Modelo":
    st.markdown('<p class="main-header">🧠 Auditoría del Algoritmo</p>', unsafe_allow_html=True)
    st.write("Visualice cómo el Random Forest toma las decisiones comerciales.")
    
    importancias = modelo.feature_importances_
    df_imp = pd.DataFrame({'Variable': features, 'Importancia': importancias}).sort_values('Importancia', ascending=True)
    
    fig_imp = px.bar(df_imp, x='Importancia', y='Variable', orientation='h', 
                     title='Impacto de las Variables en el Método de Pago',
                     color='Importancia', color_continuous_scale='Viridis')
    st.plotly_chart(fig_imp, use_container_width=True)
    
    st.info("""
    **¿Qué significa este gráfico?**
    Muestra cuáles son las variables operativas que más influyen cuando el algoritmo decide si una venta se irá a Crédito o se pagará de Contado. En distribuidoras reales, usualmente el **Subtotal** o la **Cantidad** dictaminan las reglas de crédito.
    """)

# ===========================================================================
# MÓDULO 4: ESCENARIOS WHAT-IF
# ===========================================================================
elif modulo == "4. Escenarios What-If":
    st.markdown('<p class="main-header">⚖️ Simulador de Escenarios (A/B)</p>', unsafe_allow_html=True)
    st.write("Ajuste los parámetros en tiempo real para ver cómo cambia la probabilidad de pago.")
    
    colA, colB = st.columns(2)
    
    with colA:
        st.subheader("Escenario A (Pequeño Comercio)")
        cant_a = st.slider("Cantidad A", 1, 500, 10, key="ca")
        precio_a = st.slider("Precio A ($)", 1.0, 100.0, 25.0, key="pa")
        costo_a = st.slider("Costo A ($)", 1.0, 100.0, 15.0, key="coa")
        subt_a = cant_a * precio_a
        st.metric("Subtotal A", f"${subt_a:.2f}")
        
        pred_a = modelo.predict_proba(pd.DataFrame([[cant_a, precio_a, costo_a, subt_a]], columns=features))[0]
        
    with colB:
        st.subheader("Escenario B (Gran Volumen)")
        cant_b = st.slider("Cantidad B", 1, 500, 350, key="cb")
        precio_b = st.slider("Precio B ($)", 1.0, 100.0, 20.0, key="pb")
        costo_b = st.slider("Costo B ($)", 1.0, 100.0, 15.0, key="cob")
        subt_b = cant_b * precio_b
        st.metric("Subtotal B", f"${subt_b:.2f}")
        
        pred_b = modelo.predict_proba(pd.DataFrame([[cant_b, precio_b, costo_b, subt_b]], columns=features))[0]

    # Gráfico comparativo A/B
    st.write("---")
    st.subheader("Comparativa de Probabilidades (Contado vs Crédito)")
    
    fig_ab = go.Figure(data=[
        go.Bar(name='Escenario A', x=clases, y=pred_a*100, marker_color='#3498db'),
        go.Bar(name='Escenario B', x=clases, y=pred_b*100, marker_color='#9b59b6')
    ])
    fig_ab.update_layout(barmode='group', yaxis_title="Probabilidad (%)", yaxis=dict(range=[0, 100]))
    st.plotly_chart(fig_ab, use_container_width=True)