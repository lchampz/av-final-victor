# Análise Preditiva de Doença Cardíaca

Análise de dados completa e didática para o dataset Heart Disease Statlog utilizando Machine Learning Explicável (XAI).

## Pré-requisitos

- Python 3.9 ou superior
- pip

## Instalação

1. **Criar e ativar o ambiente virtual:**

```bash
python3 -m venv venv
source venv/bin/activate  # No macOS/Linux
# ou
venv\Scripts\activate  # No Windows
```

2. **Instalar as dependências:**

```bash
pip install -r requirements.txt
```

## Uso

1. **Baixar o dataset:**

   - Acesse: https://www.kaggle.com/datasets/ritwikb3/heart-disease-statlog
   - Baixe o arquivo e salve como `heart.csv` na raiz do projeto

2. **Executar a análise:**

```bash
python analise_heart_disease.py
```

A análise irá:

- Carregar e explorar os dados
- Pré-processar as features (padronização e encoding)
- Calcular correlações e gerar visualizações
- Treinar um modelo de Regressão Logística
- Avaliar o modelo com métricas de saúde
- Gerar gráficos salvos como PNG

## Estrutura do Projeto

- `analise_heart_disease.py` - Código Python completo da análise
- `documentacao_logica.md` - Documentação detalhada e justificativas
- `requirements.txt` - Dependências do projeto
- `dataset.md` - Informações sobre o dataset

## Arquivos Gerados

A execução do script gera os seguintes arquivos de visualização:

- `heatmap_correlacao.png` - Mapa de calor das correlações
- `correlacoes_target.png` - Gráfico das correlações com target
- `matriz_confusao.png` - Matriz de confusão do modelo
- `coeficientes_modelo.png` - Importância das features
