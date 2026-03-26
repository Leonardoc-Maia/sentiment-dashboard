# Sentiment Dashboard

Um dashboard interativo para análise de sentimentos em tweets em tempo real, construído com **Streamlit**, **VADER (NLTK)** e o dataset **Sentiment140**.

## Objetivo

Explorar e visualizar padrões de sentimento em um conjunto de 1.6 milhões de tweets, permitindo:
- Análise preditiva de sentimentos (Positivo, Neutro, Negativo)
- Visualização interativa de tendências
- Geração de word clouds por sentimento
- Filtros dinâmicos de dados

## Funcionalidades

### Visualizações
- **Distribuição de sentimentos** - Gráfico de pizza mostrando proporção de sentimentos
- **Histograma de scores** - Distribuição dos scores compound do VADER
- **Série temporal** - Evolução dos sentimentos ao longo das datas
- **Word Cloud** - Nuvem de palavras por sentimento ou todos os dados
- **Usuários mais ativos** - Ranking de usuários com maior volume de tweets

### Controles Interativos
- **Seleção de amostra** - De 1.000 a 50.000 tweets (impacta performance)
- **Filtros de sentimento** - Habilitar/desabilitar categorias
- **Filtro de score** - Range de -1.0 a +1.0 (compound score)
- **Customização de Word Cloud** - Selecionar sentimento e máximo de palavras

### Performance
- Cache automático de dados com `@st.cache_data`
- Amostragem aleatória para evitar travamentos
- Lazy loading de visualizações

## Estrutura do Projeto

```
sentiment-dashboard/
├── app.py                          # Aplicação principal (Streamlit)
├── analyzer.py                     # Módulo de análise de sentimentos
├── requirements.txt                # Dependências Python
├── README.md                       # Esta documentação
└── data/
    └── training.1600000.processed.noemoticon.csv  # Dataset Sentiment140
```

## Dependências

| Pacote | Versão | Função |
|--------|--------|--------|
| `streamlit` | - | Framework web para dashboard |
| `pandas` | - | Manipulação e análise de dados |
| `nltk` | - | Natural Language Toolkit (VADER) |
| `plotly` | - | Gráficos interativos |
| `matplotlib` | - | Visualizações (word cloud) |
| `wordcloud` | - | Geração de nuvem de palavras |

## Como Executar

### 1. Preparar Ambiente

```bash
# Criar ambiente virtual (opcional, mas recomendado)
python -m venv venv

# Ativar ambiente (Windows)
venv\Scripts\activate

# Ativar ambiente (Linux/Mac)
source venv/bin/activate
```

### 2. Instalar Dependências

```bash
pip install -r requirements.txt
```

### 3. Executar o Dashboard

```bash
streamlit run app.py
```

O dashboard abrirá automaticamente em `http://localhost:8501`

## 🔍 Detalhes Técnicos

### Análise de Sentimento (VADER)

O módulo `analyzer.py` utiliza **VADER** (Valence Aware Dictionary and sEntiment Reasoner):

#### Componentes:
- **Limpeza de texto**: Remove links, menções, caracteres especiais
- **Tokenização**: Análise por VADER
- **Classificação**: Com base no score compound

#### Output:
```python
{
    'sentimento': 'Positivo',      # Categoria
    'compound': 0.7351,             # Score geral (-1.0 a +1.0)
    'pos': 0.364,                   # Score positivo
    'neu': 0.636,                   # Score neutro
    'neg': 0.0,                     # Score negativo
    'texto_limpo': '...'            # Texto processado
}
```

#### Limiares de Classificação:
- **Positivo**: compound ≥ 0.05
- **Negativo**: compound ≤ -0.05
- **Neutro**: -0.05 < compound < 0.05

### Dataset Sentiment140

Arquivo: `data/training.1600000.processed.noemoticon.csv`

**Origem**: Stanford University Sentiment140 Project
- **Volume**: 1.600.000 tweets
- **Rótulos**: 0 (Negativo), 4 (Positivo)
- **Período**: 2009-2010
- **Formato**: CSV codificado em latin-1

**Colunas utilizadas**:
- `target`: Rótulo original (0 ou 4)
- `date`: Data/hora do tweet
- `user`: Usuário que postou
- `text`: Conteúdo do tweet

## Métricas Principais

O dashboard exibe em tempo real:
- **Total de tweets**: Contagem na amostra filtrada
- **Positivos**: Volume e percentual
- **Neutros**: Volume e percentual
- **Negativos**: Volume e percentual
- **Score médio**: Média do compound score

## Desenvolvimento

### Estrutura do Código

#### `app.py`
- Configuração do Streamlit
- Carregamento e cache de dados
- Sidebar com controles
- Renderização de visualizações

#### `analyzer.py`
- `limpar_texto()`: Preprocessamento de tweets
- `classificar()`: Mapeia score → sentimento
- `analisar_sentimento()`: Análise de um texto
- `analisar_dataframe()`: Análise em batch

### Extensões Sugeridas

1. **Filtro de data**: Adicionar range picker para período específico
2. **Análise de emojis**: Incluir análise de emoticons removidos
3. **Hashtags trending**: Ranking de hashtags mais usadas
4. **Export de dados**: Download de resultados filtrados
5. **Análise multilíngue**: Expandir para outros idiomas
6. **API REST**: Expor análise via FastAPI

## Otimizações Implementadas

1. **Caching**: Dados carregados uma única vez
2. **Amostragem**: Reduz volume para melhor performance
3. **Lazy loading**: Gráficos renderizados sob demanda
4. **Word cloud eficiente**: Stopwords customizadas (português/inglês)
5. **Processamento vectorizado**: Uso de pandas apply para performance

## Notas Importantes

- O dataset é de 2009-2010; sarcasmo e gírias modernas podem não ser bem capturadas
- VADER é otimizado para redes sociais, mas pode não processar bem emojis removidos
- Amostra aleatória com `random_state=42` garante reproducibilidade
- Encoding latino-1 é essencial para o arquivo CSV
- Performance varia com tamanho da amostra (recomendado: 5-20k tweets)

## Troubleshooting

| Problema | Solução |
|----------|---------|
| App trava ao carregar | Reduzir tamanho da amostra no slider |
| Erro de encoding | Verificar arquivo CSV em latin-1 |
| Word cloud vazia | Verificar filtros - pode estar muito restritivo |
| Gráficos não aparecem | Limpar cache: `streamlit run app.py --logger.level=debug` |

## Referências

- [VADER Sentiment Analysis](https://github.com/cjhutto/vaderSentiment)
- [Sentiment140 Dataset](http://www.sentiment140.appspot.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Plotly Express](https://plotly.com/python/plotly-express/)
- [WordCloud Python](https://github.com/amueller/word_cloud)

---

**Desenvolvido usando Python, Streamlit e VADER**
