import re
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Baixar o vader automaticamente se ainda não estiver presente
nltk.download('vader_lexicon', quiet=True)

# Instancia global
_sid = SentimentIntensityAnalyzer()

def limpar_texto(texto: str) -> str:
    """Remove links, menções e caracteres especiais do texto."""
    texto = str(texto)
    texto = re.sub(r'http\S+|www\S+', '', texto)       # links
    texto = re.sub(r'@\w+', '', texto)                  # menções
    texto = re.sub(r'#(\w+)', r'\1', texto)             # hashtags (mantém a palavra)
    texto = re.sub(r'[^\w\s!?.,]', '', texto)           # caracteres estranhos
    texto = re.sub(r'\s+', ' ', texto).strip()          # espaços extras
    return texto
 
def classificar(compound: float) -> str:
    """Classifica o score compound em categoria."""
    if compound >= 0.05:
        return 'Positivo'
    elif compound <= -0.05:
        return 'Negativo'
    else:
        return 'Neutro'
 
 
def analisar_sentimento(texto: str) -> dict:
    """
    Recebe um texto e retorna um dicionário com:
    - sentimento: Positivo / Neutro / Negativo
    - compound:   score geral  (-1.0 a +1.0)
    - pos:        score positivo
    - neu:        score neutro
    - neg:        score negativo
    - texto_limpo: texto após limpeza
    """
    texto_limpo = limpar_texto(texto)
    scores = _sid.polarity_scores(texto_limpo)
    return {
        'sentimento':   classificar(scores['compound']),
        'compound':     round(scores['compound'], 4),
        'pos':          round(scores['pos'], 4),
        'neu':          round(scores['neu'], 4),
        'neg':          round(scores['neg'], 4),
        'texto_limpo':  texto_limpo,
    }
 
 
def analisar_dataframe(df, coluna_texto: str = 'text'):
    """
    Aplica análise de sentimento a um DataFrame inteiro.
    Retorna o DataFrame com colunas extras adicionadas.
    """
    resultados = df[coluna_texto].fillna('').apply(analisar_sentimento)
    df['texto_limpo'] = resultados.apply(lambda x: x['texto_limpo'])
    df['sentimento']  = resultados.apply(lambda x: x['sentimento'])
    df['compound']    = resultados.apply(lambda x: x['compound'])
    df['pos']         = resultados.apply(lambda x: x['pos'])
    df['neu']         = resultados.apply(lambda x: x['neu'])
    df['neg']         = resultados.apply(lambda x: x['neg'])

    return df