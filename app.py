import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from analyzer import analisar_dataframe

#Configuracao da pagina
st.set_page_config(
    page_title="Sentiment Dashboard",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Análise de Sentimentos — Tweets")
st.caption("Powered by VADER · Sentiment140 · 1.6M tweets")

#Carregaer dados com cache para performance
@st.cache_data(show_spinner="Carregando dataset...")
def carregar_dados(n_amostras: int):
    #O Sentiment140 não tem header — definimos manualmente
    colunas = ['target', 'id', 'date', 'flag', 'user', 'text']
    df = pd.read_csv(
        'data/training.1600000.processed.noemoticon.csv',
        encoding='latin-1',
        names=colunas,
        usecols=['target', 'date', 'user', 'text'],
    )

    #Amostra aleatória para não travar o app
    df = df.sample(n=n_amostras, random_state=42).reset_index(drop=True)

    #Converter data
    df['date'] = pd.to_datetime(df['date'], format='%a %b %d %H:%M:%S PDT %Y', errors='coerce')
    df['data'] = df['date'].dt.date

    #Rótulo original (0 = negativo, 4 = positivo no Sentiment140)
    df['rotulo_original'] = df['target'].map({0: 'Negativo', 4: 'Positivo'})

    return analisar_dataframe(df, coluna_texto='text')

#Sidebar (controles)
with st.sidebar:
    st.header("⚙️ Configurações")

    n_amostras = st.slider(
        "Quantidade de tweets a analisar",
        min_value=1_000,
        max_value=50_000,
        value=10_000,
        step=1_000,
        help="Mais tweets = análise mais completa, porém mais lenta.",
    )

    st.divider()
    st.subheader("Filtros")

    sentimentos_sel = st.multiselect(
        "Sentimento",
        options=['Positivo', 'Neutro', 'Negativo'],
        default=['Positivo', 'Neutro', 'Negativo'],
    )

    score_range = st.slider(
        "Score compound",
        min_value=-1.0,
        max_value=1.0,
        value=(-1.0, 1.0),
        step=0.05,
    )

    st.divider()
    st.subheader("Word Cloud")
    wc_sentimento = st.selectbox(
        "Gerar nuvem para",
        options=['Todos', 'Positivo', 'Neutro', 'Negativo'],
    )
    max_palavras = st.slider("Máximo de palavras", 50, 300, 150)


#Carregar dados
df = carregar_dados(n_amostras)

#Aplicar filtros
mask = (
    df['sentimento'].isin(sentimentos_sel) &
    df['compound'].between(score_range[0], score_range[1])
)
df_f = df[mask].copy()

#Metricas rapidas
total = len(df_f)
n_pos = (df_f['sentimento'] == 'Positivo').sum()
n_neu = (df_f['sentimento'] == 'Neutro').sum()
n_neg = (df_f['sentimento'] == 'Negativo').sum()
score_medio = df_f['compound'].mean()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total de tweets", f"{total:,}")
c2.metric("😊 Positivos",    f"{n_pos:,}",  f"{n_pos/total*100:.1f}%" if total else "—")
c3.metric("😐 Neutros",      f"{n_neu:,}",  f"{n_neu/total*100:.1f}%" if total else "—")
c4.metric("😠 Negativos",    f"{n_neg:,}",  f"{n_neg/total*100:.1f}%" if total else "—")
c5.metric("Score médio",     f"{score_medio:.3f}" if total else "—")

st.divider()

#Graficos (linha 01)
col_a, col_b = st.columns(2)

COR_MAP = {'Positivo': '#2ecc71', 'Neutro': '#95a5a6', 'Negativo': '#e74c3c'}

with col_a:
    st.subheader("Distribuição de sentimentos")
    contagem = df_f['sentimento'].value_counts().reset_index()
    contagem.columns = ['sentimento', 'count']
    fig_pie = px.pie(
        contagem,
        names='sentimento',
        values='count',
        color='sentimento',
        color_discrete_map=COR_MAP,
        hole=0.4,
    )
    fig_pie.update_traces(textposition='inside', textinfo='percent+label')
    fig_pie.update_layout(showlegend=False, margin=dict(t=10, b=10))
    st.plotly_chart(fig_pie, use_container_width=True)

with col_b:
    st.subheader("Distribuição dos scores (compound)")
    fig_hist = px.histogram(
        df_f,
        x='compound',
        nbins=60,
        color='sentimento',
        color_discrete_map=COR_MAP,
        barmode='overlay',
        opacity=0.75,
    )
    fig_hist.update_layout(margin=dict(t=10, b=10), legend_title_text='')
    st.plotly_chart(fig_hist, use_container_width=True)

#Grafico (linha temporal)
st.subheader("📅 Sentimento ao longo do tempo")

if df_f['data'].notna().sum() > 0:
    serie = (
        df_f.groupby(['data', 'sentimento'])
        .size()
        .reset_index(name='count')
    )
    fig_line = px.line(
        serie,
        x='data',
        y='count',
        color='sentimento',
        color_discrete_map=COR_MAP,
        markers=False,
    )
    fig_line.update_layout(margin=dict(t=10, b=10), legend_title_text='')
    st.plotly_chart(fig_line, use_container_width=True)
else:
    st.info("Dados de data não disponíveis para o filtro atual.")

#Word Cloud
st.subheader(f"☁️ Word Cloud — {wc_sentimento}")

df_wc = df_f if wc_sentimento == 'Todos' else df_f[df_f['sentimento'] == wc_sentimento]
texto_wc = " ".join(df_wc['texto_limpo'].dropna().tolist())

if texto_wc.strip():
    COR_WC = {
        'Positivo': 'Greens',
        'Negativo': 'Reds',
        'Neutro':   'Greys',
        'Todos':    'Blues',
    }
    wc = WordCloud(
        width=1400,
        height=400,
        background_color='white',
        colormap=COR_WC.get(wc_sentimento, 'Blues'),
        max_words=max_palavras,
        collocations=False,
        stopwords={'the','to','a','i','is','it','in','and','of','for',
                   'this','that','on','at','s','t','co','rt','amp'},
    ).generate(texto_wc)
    fig_wc, ax = plt.subplots(figsize=(14, 4))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    st.pyplot(fig_wc)
else:
    st.warning("Nenhum texto disponível para gerar a nuvem com os filtros atuais.")

#Top usuários
st.subheader("👤 Usuários mais ativos na amostra")
top_users = (
    df_f.groupby('user')['sentimento']
    .value_counts()
    .unstack(fill_value=0)
    .assign(total=lambda x: x.sum(axis=1))
    .sort_values('total', ascending=False)
    .head(10)
    .reset_index()
)
st.dataframe(top_users, use_container_width=True, hide_index=True)

#Tabela de tweets
st.subheader("📋 Tweets analisados")

busca = st.text_input("🔍 Buscar por palavra no tweet", "")
df_tabela = df_f[df_f['texto_limpo'].str.contains(busca, case=False, na=False)] if busca else df_f

st.dataframe(
    df_tabela[['text', 'sentimento', 'compound', 'user', 'data']]
    .head(200)
    .rename(columns={
        'text':       'Tweet original',
        'sentimento': 'Sentimento',
        'compound':   'Score',
        'user':       'Usuário',
        'data':       'Data',
    }),
    use_container_width=True,
    hide_index=True,
)

st.caption(f"Exibindo até 200 de {len(df_tabela):,} tweets filtrados.")