"""
Dashboard Analítico Premium - Distribuidora DB Limpia
Predicción de Método de Pago (Contado vs Crédito)
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import (confusion_matrix, roc_curve, auc, 
                             accuracy_score, precision_score, recall_score, f1_score)
import os
import time

# ===========================================================================
# 1. CONFIGURACIÓN DE LA PÁGINA Y CSS PREMIUM
# ===========================================================================
st.set_page_config(page_title="DB Limpia | Riesgo Crediticio", page_icon="🧼", layout="wide")

st.markdown("""
<style>
    .main-header { font-size: 2.8rem; color: #ffffff; font-weight: 800; margin-bottom: 0px; text-shadow: 1px 1px 2px rgba(0,0,0,0.2); }
    .sub-header { font-size: 1.2rem; color: #94a3b8; margin-bottom: 25px; }
    .kpi-card { 
        background-color: #ffffff; 
        color: #0f172a; 
        border-left: 6px solid #2ecc71; 
        padding: 20px; 
        border-radius: 10px; 
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1); 
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .kpi-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
    }
    .kpi-title { font-size: 1rem; color: #64748b; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
    .kpi-value { font-size: 2.2rem; font-weight: 700; margin-top: 5px; }
    .metric-container { background-color: #f8fafc; padding: 15px; border-radius: 8px; text-align: center; border: 1px solid #e2e8f0; }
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
COLOR_CONTADO = "#10b981" # Verde esmeralda
COLOR_CREDITO = "#ef4444" # Rojo coral
COLOR_FONDO_GRAFICO = "rgba(0,0,0,0)"

# ===========================================================================
# 3. BARRA LATERAL (SIDEBAR)
# ===========================================================================
st.sidebar.image("image_944d63.png", width=160)
st.sidebar.markdown("---")
modulo = st.sidebar.radio("📌 Menú Principal:", 
    ["1. Auditoría Individual", "2. Inteligencia de Negocio (Lote)", "3. Simulador What-If"]
)

st.sidebar.markdown("---")
st.sidebar.caption("🚀 Motor: **Random Forest AI**")
st.sidebar.caption("🏢 Distribuidora DB Limpia © 2026")

if not modelo:
    st.stop()

# ===========================================================================
# MÓDULO 1: PREDICCIÓN INDIVIDUAL
# ===========================================================================
if modulo == "1. Auditoría Individual":
    st.markdown('<p class="main-header">🧼 Auditoría Predictiva en Tiempo Real</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Evaluación instantánea de riesgo crediticio para facturación en caja.</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1.2])
    
    with col1:
        with st.container(border=True):
            st.subheader("🛒 Ingreso de Parámetros")
            cantidad = st.number_input("📦 Cantidad de artículos", min_value=1, max_value=1000, value=25, step=1)
            costo = st.number_input("💰 Costo Unitario ($)", min_value=0.1, max_value=500.0, value=15.5)
            precio = st.number_input("🏷️ Precio de Venta ($)", min_value=0.1, max_value=600.0, value=22.0)
            subtotal_calc = round(cantidad * precio, 2)
            subtotal = st.number_input("📉 Subtotal Facturado ($)", min_value=0.1, max_value=100000.0, value=subtotal_calc)
            
            st.markdown("<br>", unsafe_allow_html=True)
            ejecutar = st.button("🧠 Ejecutar Motor de Inteligencia Artificial", type="primary", use_container_width=True)

    with col2:
        if ejecutar:
            with st.spinner('Conectando con modelo predictivo...'):
                time.sleep(1)
                
            X_input = pd.DataFrame([[cantidad, precio, costo, subtotal]], columns=features)
            pred_idx = modelo.predict(X_input)[0]
            probabilidades = modelo.predict_proba(X_input)[0]
            clase_predicha = clases[pred_idx]
            confianza = probabilidades[pred_idx]
            
            color_gauge = COLOR_CREDITO if clase_predicha == "Crédito" else COLOR_CONTADO
            st.toast(f'Análisis completado: Transacción a {clase_predicha}', icon='✅')
            
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = confianza * 100,
                title = {'text': f"Veredicto: {clase_predicha}", 'font': {'size': 26, 'color': color_gauge}},
                number = {'suffix': "%", 'font': {'color': color_gauge}},
                gauge = {
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                    'bar': {'color': color_gauge},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [{'range': [0, 50], 'color': "#f1f5f9"}, {'range': [50, 80], 'color': "#cbd5e1"}]
                }
            ))
            fig_gauge.update_layout(height=320, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor=COLOR_FONDO_GRAFICO)
            st.plotly_chart(fig_gauge, use_container_width=True)
            
            if clase_predicha == "Crédito":
                st.error("**🛑 RIESGO DETECTADO:** Transacción con alto patrón de crédito. Se requiere firma de pagaré y validación de límite de saldo antes de despachar.", icon="🚨")
            else:
                st.success("**✅ LUZ VERDE:** Operación de alta liquidez. Proceda con el cobro al contado en caja.", icon="💰")

# ===========================================================================
# MÓDULO 2: ANÁLISIS POR LOTE Y MODELO
# ===========================================================================
elif modulo == "2. Inteligencia de Negocio (Lote)":
    st.markdown('<p class="main-header">📊 Dashboard de Inteligencia de Negocio</p>', unsafe_allow_html=True)
    st.write("Análisis masivo extraído automáticamente de la base de datos maestra (`master_analytics_distribuidora.csv`).")
    
    archivo_csv = "master_analytics_distribuidora.csv"
    
    if os.path.exists(archivo_csv):
        df_completo = pd.read_csv(archivo_csv, sep=";")
        
        if all(col in df_completo.columns for col in features):
            with st.spinner("Procesando miles de transacciones mediante Machine Learning..."):
                time.sleep(1)
                
                # Predicciones
                X_batch = df_completo[features]
                predicciones = modelo.predict(X_batch)
                probs = modelo.predict_proba(X_batch).max(axis=1)
                
                df_completo['Prediccion_Metodo'] = [clases[i] for i in predicciones]
                df_completo['Confianza_%'] = (probs * 100).round(2)
                
                # KPIs
                total_transacciones = len(df_completo)
                total_credito = len(df_completo[df_completo['Prediccion_Metodo'] == 'Crédito'])
                total_contado = total_transacciones - total_credito
                
                st.markdown("<br>", unsafe_allow_html=True)
                kpi1, kpi2, kpi3 = st.columns(3)
                kpi1.markdown(f'<div class="kpi-card" style="border-left-color: #3b82f6;"><div class="kpi-title">Volumen Operativo</div><div class="kpi-value">{total_transacciones:,}</div></div>', unsafe_allow_html=True)
                kpi2.markdown(f'<div class="kpi-card" style="border-left-color: {COLOR_CREDITO};"><div class="kpi-title">Proyección Crédito</div><div class="kpi-value">{total_credito:,}</div></div>', unsafe_allow_html=True)
                kpi3.markdown(f'<div class="kpi-card" style="border-left-color: {COLOR_CONTADO};"><div class="kpi-title">Proyección Contado</div><div class="kpi-value">{total_contado:,}</div></div>', unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                
                
                
                # Gráficos de Distribución
                col_chart1, col_chart2 = st.columns(2)
                fig_donut = px.pie(df_completo, names='Prediccion_Metodo', title='Distribución de Riesgo Proyectado', hole=0.5,
                                   color='Prediccion_Metodo', color_discrete_map={'Crédito': COLOR_CREDITO, 'Contado': COLOR_CONTADO})
                fig_donut.update_traces(textposition='inside', textinfo='percent+label')
                col_chart1.plotly_chart(fig_donut, use_container_width=True)
                
                fig_hist = px.histogram(df_completo, x='Confianza_%', color='Prediccion_Metodo', barmode='overlay',
                                        title='Certeza Algorítmica del Modelo', color_discrete_map={'Crédito': COLOR_CREDITO, 'Contado': COLOR_CONTADO})
                col_chart2.plotly_chart(fig_hist, use_container_width=True)
                
                st.write("---")
                
                # =====================================================================
                # AUDITORÍA DE LA IA (AQUÍ ESTÁN LOS GRÁFICOS DEL COLAB)
                # =====================================================================
                st.subheader("🧠 Auditoría Científica del Algoritmo (Caja Blanca)")
                
                # Creación de Pestañas
                tab1, tab2 = st.tabs(["📊 Matriz e Importancia", "🎯 Curva ROC y Métricas Avanzadas"])
                
                with tab1:
                    col_adv1, col_adv2 = st.columns(2)
                    with col_adv1:
                        importancias = modelo.feature_importances_
                        df_imp = pd.DataFrame({'Variable': features, 'Importancia': importancias}).sort_values('Importancia', ascending=True)
                        fig_imp = px.bar(df_imp, x='Importancia', y='Variable', orientation='h', title='Importancia de Variables (Features)', color='Importancia', color_continuous_scale='Blues')
                        fig_imp.update_layout(template="plotly_white")
                        st.plotly_chart(fig_imp, use_container_width=True)
                    
                    with col_adv2:
                        if 'tipo' in df_completo.columns:
                            cm = confusion_matrix(df_completo['tipo'], df_completo['Prediccion_Metodo'], labels=clases)
                            fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale='Blues', x=clases, y=clases, aspect="auto",
                                               labels=dict(x="Predicción de la IA", y="Realidad en Base de Datos", color="Nº Facturas"))
                            fig_cm.update_layout(title="Matriz de Confusión")
                            st.plotly_chart(fig_cm, use_container_width=True)

                with tab2:
                    if 'tipo' in df_completo.columns:
                        # Calcular Métricas
                        y_true = df_completo['tipo']
                        y_pred = df_completo['Prediccion_Metodo']
                        
                        acc = accuracy_score(y_true, y_pred)
                        # Asumiendo 'Crédito' como la clase de interés para precision/recall
                        pos_label = 'Crédito' if 'Crédito' in clases else clases[1]
                        prec = precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
                        rec = recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
                        f1 = f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0)

                        st.write(f"**Rendimiento del Modelo frente a datos históricos (Clase positiva: {pos_label})**")
                        m1, m2, m3, m4 = st.columns(4)
                        m1.markdown(f'<div class="metric-container" style="color: black;"><h5>Exactitud (Accuracy)</h5><h2>{acc*100:.1f}%</h2></div>', unsafe_allow_html=True)
                        m2.markdown(f'<div class="metric-container" style="color: black;"><h5>Precisión</h5><h2>{prec*100:.1f}%</h2></div>', unsafe_allow_html=True)
                        m3.markdown(f'<div class="metric-container" style="color: black;"><h5>Sensibilidad (Recall)</h5><h2>{rec*100:.1f}%</h2></div>', unsafe_allow_html=True)
                        m4.markdown(f'<div class="metric-container" style="color: black;"><h5>F1-Score</h5><h2>{f1*100:.1f}%</h2></div>', unsafe_allow_html=True)
                                                
                        # Curva ROC
                        try:
                            y_true_bin = (y_true == pos_label).astype(int)
                            idx_pos = list(clases).index(pos_label)
                            y_scores = modelo.predict_proba(X_batch)[:, idx_pos]
                            
                            fpr, tpr, thresholds = roc_curve(y_true_bin, y_scores)
                            roc_auc = auc(fpr, tpr)
                            
                            fig_roc = px.area(x=fpr, y=tpr, title=f'Curva ROC (AUC = {roc_auc:.3f})',
                                              labels=dict(x='Tasa de Falsos Positivos', y='Tasa de Verdaderos Positivos'))
                            fig_roc.add_shape(type='line', line=dict(dash='dash', color='gray'), x0=0, x1=1, y0=0, y1=1)
                            fig_roc.update_layout(template="plotly_white", height=400)
                            st.plotly_chart(fig_roc, use_container_width=True)
                        except Exception as e:
                            st.warning(f"No se pudo generar la curva ROC: {e}")
                    else:
                        st.info("Para ver las métricas avanzadas, el CSV debe contener la columna original 'tipo'.")

                # Exportación
                with st.expander("Ver Base de Datos Procesada ⬇️"):
                    columnas_mostrar = ['codigoFactura', 'fecha', 'nombre_cliente', 'subtotal', 'Prediccion_Metodo', 'Confianza_%']
                    columnas_validas = [col for col in columnas_mostrar if col in df_completo.columns]
                    st.dataframe(df_completo[columnas_validas] if columnas_validas else df_completo, use_container_width=True)
                    csv_export = df_completo.to_csv(index=False, sep=";").encode('utf-8')
                    st.download_button("📥 Descargar Reporte Completo (CSV)", csv_export, "reporte_clasificacion_dblimpia.csv", "text/csv")
        else:
            st.error(f"Formato incorrecto. El CSV requiere las columnas: {features}.")
    else:
        st.error(f"❌ No se encontró '{archivo_csv}' en el servidor.")

# ===========================================================================
# MÓDULO 3: ESCENARIOS WHAT-IF
# ===========================================================================
elif modulo == "3. Simulador What-If":
    st.markdown('<p class="main-header">⚖️ Simulador de Estrategias (A/B)</p>', unsafe_allow_html=True)
    st.write("Juega con los parámetros en tiempo real para observar cómo la IA reajusta los márgenes de riesgo.")
    
    colA, colB = st.columns(2)
    
    with colA:
        with st.container(border=True):
            st.subheader("🔵 Escenario A (Minorista)")
            cant_a = st.slider("Cantidad A", 1, 500, 15, key="ca")
            precio_a = st.slider("Precio A ($)", 1.0, 100.0, 45.0, key="pa")
            costo_a = st.slider("Costo A ($)", 1.0, 100.0, 30.0, key="coa")
            subt_a = cant_a * precio_a
            st.metric("Subtotal A Generado", f"${subt_a:,.2f}")
            pred_a = modelo.predict_proba(pd.DataFrame([[cant_a, precio_a, costo_a, subt_a]], columns=features))[0]
        
    with colB:
        with st.container(border=True):
            st.subheader("🟣 Escenario B (Mayorista)")
            cant_b = st.slider("Cantidad B", 1, 500, 400, key="cb")
            precio_b = st.slider("Precio B ($)", 1.0, 100.0, 40.0, key="pb")
            costo_b = st.slider("Costo B ($)", 1.0, 100.0, 30.0, key="cob")
            subt_b = cant_b * precio_b
            st.metric("Subtotal B Generado", f"${subt_b:,.2f}")
            pred_b = modelo.predict_proba(pd.DataFrame([[cant_b, precio_b, costo_b, subt_b]], columns=features))[0]

    st.write("---")
    st.subheader("📊 Batalla de Probabilidades")
    
    fig_ab = go.Figure(data=[
        go.Bar(name='Escenario A', x=clases, y=pred_a*100, marker_color='#3b82f6', text=[f"{val*100:.1f}%" for val in pred_a], textposition='auto'),
        go.Bar(name='Escenario B', x=clases, y=pred_b*100, marker_color='#8b5cf6', text=[f"{val*100:.1f}%" for val in pred_b], textposition='auto')
    ])
    fig_ab.update_layout(barmode='group', yaxis_title="Nivel de Certeza (%)", yaxis=dict(range=[0, 105]), template="plotly_white")
    st.plotly_chart(fig_ab, use_container_width=True)