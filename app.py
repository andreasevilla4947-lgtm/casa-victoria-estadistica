import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title='Casa Victoria | Estadística', page_icon='🌿', layout='wide')
st.title('🌿 Casa Victoria | Análisis estadístico')
st.caption('Media, moda, mediana y regresión lineal')
archivo = st.file_uploader('Carga un archivo CSV', type=['csv'])
if archivo is None:
    st.info('Selecciona un archivo CSV para comenzar.')
    st.stop()
try:
    df = pd.read_csv(archivo, sep=None, engine='python')
except Exception as e:
    st.error(f'No se pudo leer el CSV: {e}')
    st.stop()
cols = df.select_dtypes(include='number').columns.tolist()
if len(df.columns) < 4 or len(cols) < 3:
    st.error('El CSV debe tener al menos cuatro columnas, tres numéricas.')
    st.stop()
st.subheader('Datos cargados')
st.dataframe(df, use_container_width=True)
var = st.selectbox('Variable para las medidas estadísticas', cols)
s = df[var].replace([np.inf, -np.inf], np.nan).dropna()
if s.empty:
    st.error('La variable no tiene datos válidos.')
    st.stop()
media, mediana = s.mean(), s.median()
modas = s.mode() if s.value_counts().max() > 1 else pd.Series(dtype=float)
a,b,c = st.columns(3)
a.metric('Media', f'{media:.2f}')
b.metric('Moda', ', '.join(f'{v:g}' for v in modas) if len(modas) else 'Sin moda')
c.metric('Mediana', f'{mediana:.2f}')
for titulo, valores in [('Media', [media]), ('Moda', modas.tolist()), ('Mediana', [mediana])]:
    st.subheader(titulo)
    fig, ax = plt.subplots(figsize=(7,2.8))
    ax.hist(s, bins='auto', color='#b8c2a6', edgecolor='white')
    for i,v in enumerate(valores):
        ax.axvline(v, color='#556b2f', linestyle='--', linewidth=2, label=f'{titulo}: {v:.2f}')
    if valores: ax.legend()
    else: ax.set_title('No existen valores repetidos')
    ax.set(xlabel=var, ylabel='Frecuencia')
    st.pyplot(fig); plt.close(fig)
st.subheader('Regresión lineal')
xcol = st.selectbox('Variable independiente (X)', cols)
ycol = st.selectbox('Variable dependiente (Y)', [c for c in cols if c != xcol])
p = df[[xcol,ycol]].replace([np.inf,-np.inf],np.nan).dropna()
if len(p)<2 or p[xcol].nunique()<2:
    st.warning('Se necesitan al menos dos valores distintos de X.')
else:
    x,y = p[xcol].to_numpy(dtype=float),p[ycol].to_numpy(dtype=float)
    m,b = np.polyfit(x,y,1)
    pred=m*x+b
    total=np.sum((y-y.mean())**2)
    st.write(f'Ecuación: y = {m:.4f}x + ({b:.4f})')
    if total>0: st.write(f'R² = {1-np.sum((y-pred)**2)/total:.4f}')
    fig,ax=plt.subplots(figsize=(7,3.5))
    ax.scatter(x,y,color='#556b2f',label='Observaciones')
    xx=np.linspace(x.min(),x.max(),100)
    ax.plot(xx,m*xx+b,color='#b87850',label='Regresión lineal')
    ax.set(xlabel=xcol,ylabel=ycol); ax.legend()
    st.pyplot(fig); plt.close(fig)
