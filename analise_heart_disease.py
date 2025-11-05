"""
BLOCO 1: Código Python de Análise de Dados
Análise Preditiva de Doença Cardíaca - Dataset Heart Disease Statlog
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns
import kagglehub
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# =============================================================================
# DICIONÁRIO DE VARIÁVEIS - LEGENDA EXPLICATIVA
# =============================================================================
LEGENDA_VARIAVEIS = {
    # Variáveis numéricas
    'age': 'Idade do paciente (anos)',
    'trestbps': 'Pressão arterial em repouso (mm/HG)',
    'chol': 'Colesterol sérico (mg/dl)',
    'thalach': 'Frequência cardíaca máxima alcançada (bpm)',
    'oldpeak': 'Depressão do segmento ST induzida por exercício (relativo ao repouso)',
    
    # Variáveis categóricas após one-hot encoding
    'sex_0': 'Sexo: Feminino (0)',
    'sex_1': 'Sexo: Masculino (1)',
    
    'cp_0': 'Tipo de dor no peito: Angina típica (0)',
    'cp_1': 'Tipo de dor no peito: Angina atípica (1)',
    'cp_2': 'Tipo de dor no peito: Dor não anginal (2)',
    'cp_3': 'Tipo de dor no peito: Assintomática (3)',
    
    'fbs_0': 'Glicemia em jejum <= 120 mg/dl (0)',
    'fbs_1': 'Glicemia em jejum > 120 mg/dl (1)',
    
    'restecg_0': 'ECG em repouso: Normal (0)',
    'restecg_1': 'ECG em repouso: Anormalidade onda ST-T (1)',
    'restecg_2': 'ECG em repouso: Hipertrofia ventricular esquerda provável (2)',
    
    'exang_0': 'Angina induzida por exercício: Não (0)',
    'exang_1': 'Angina induzida por exercício: Sim (1)',
    
    'slope_0': 'Inclinação do segmento ST no pico: Ascendente (0)',
    'slope_1': 'Inclinação do segmento ST no pico: Plana (1)',
    'slope_2': 'Inclinação do segmento ST no pico: Descendente (2)',
    
    'ca_0': 'Número de vasos principais coloridos: 0 vasos',
    'ca_1': 'Número de vasos principais coloridos: 1 vaso',
    'ca_2': 'Número de vasos principais coloridos: 2 vasos',
    'ca_3': 'Número de vasos principais coloridos: 3 vasos',
    
    'thal_1': 'Talassemia: Fluxo sanguíneo normal (1)',
    'thal_2': 'Talassemia: Defeito fixo - sem fluxo (2)',
    'thal_3': 'Talassemia: Defeito reversível - fluxo anormal (3)',
    
    'target': 'Presença de doença cardíaca (0: ausente, 1: presente)'
}

def get_var_description(var_name):
    """Retorna a descrição de uma variável"""
    # Remove sufixos de one-hot encoding para buscar descrição base
    base_name = var_name.split('_')[0]
    
    # Se está no dicionário direto, retorna
    if var_name in LEGENDA_VARIAVEIS:
        return LEGENDA_VARIAVEIS[var_name]
    
    # Tenta buscar descrição base
    if base_name in LEGENDA_VARIAVEIS:
        return f"{LEGENDA_VARIAVEIS[base_name]} - Categoria: {var_name}"
    
    return var_name

# =============================================================================
# LEITURA E VISÃO GERAL DOS DADOS
# =============================================================================
# Carregando dataset diretamente do Kaggle
dataset_path = kagglehub.dataset_download("ritwikb3/heart-disease-statlog")
df = pd.read_csv(f"{dataset_path}/Heart_disease_statlog.csv")
print("=" * 80)
print("PRIMEIRAS LINHAS DO DATASET")
print("=" * 80)
print(df.head())
print("\n")

print("=" * 80)
print("INFORMAÇÕES SOBRE O DATASET")
print("=" * 80)
print(df.info())
print("\n")

print("=" * 80)
print("ESTATÍSTICAS DESCRITIVAS")
print("=" * 80)
print(df.describe())
print("\n")

# =============================================================================
# PRÉ-PROCESSAMENTO E LIMPEZA DOS DADOS
# =============================================================================
# Verificação de valores ausentes (o dataset não possui, mas é boa prática verificar)
print("=" * 80)
print("VERIFICAÇÃO DE VALORES AUSENTES")
print("=" * 80)
print("Valores ausentes por coluna:")
print(df.isnull().sum())
print("\nTotal de valores ausentes:", df.isnull().sum().sum())
print("\n")

target = df['target']
features_numericas = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
features_categoricas = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']

X_numericas = df[features_numericas].copy()
X_categoricas = df[features_categoricas].copy()

# =============================================================================
# PADRONIZAÇÃO DAS FEATURES NUMÉRICAS (STANDARDSCALER)
# =============================================================================
# Padronização: transforma dados para média zero e desvio padrão unitário
scaler = StandardScaler()
X_numericas_scaled = scaler.fit_transform(X_numericas)
X_numericas_scaled = pd.DataFrame(X_numericas_scaled, columns=features_numericas)

print("=" * 80)
print("PADRONIZAÇÃO DAS FEATURES NUMÉRICAS")
print("=" * 80)
print("Estatísticas após padronização (média deve ser ~0 e desvio padrão ~1):")
print(X_numericas_scaled.describe())
print("\n")

# =============================================================================
# ONE-HOT ENCODING DAS FEATURES CATEGÓRICAS
# =============================================================================
# Converte variáveis categóricas em variáveis binárias (dummy variables)
X_categoricas_encoded = pd.get_dummies(X_categoricas, columns=features_categoricas, drop_first=False)

print("=" * 80)
print("ONE-HOT ENCODING DAS FEATURES CATEGÓRICAS")
print("=" * 80)
print(f"Shape antes do encoding: {X_categoricas.shape}")
print(f"Shape após o encoding: {X_categoricas_encoded.shape}")
print(f"Colunas criadas: {list(X_categoricas_encoded.columns)}")
print("\n")

# =============================================================================
# CONCATENAÇÃO DAS FEATURES PRÉ-PROCESSADAS
# =============================================================================
X_final = pd.concat([X_numericas_scaled, X_categoricas_encoded], axis=1)

print("=" * 80)
print("DATASET FINAL PRÉ-PROCESSADO")
print("=" * 80)
print(f"Shape do dataset final: {X_final.shape}")
print(f"Número de features: {X_final.shape[1]}")
print(f"Número de observações: {X_final.shape[0]}")
print("\n")

# =============================================================================
# ANÁLISE DE CORRELAÇÃO E VISUALIZAÇÃO
# =============================================================================
df_correlacao = X_final.copy()
df_correlacao['target'] = target
matriz_correlacao = df_correlacao.corr()
correlacoes_target = matriz_correlacao['target'].drop('target').sort_values(ascending=False, key=abs)

print("=" * 80)
print("CORRELAÇÕES COM A VARIÁVEL TARGET")
print("=" * 80)
print("Top 10 features com maior correlação (em valor absoluto) com target:")
print(correlacoes_target.head(10))
print("\n")

# Mapa de Calor (Heatmap) das correlações
fig, ax = plt.subplots(figsize=(22, 18))
mask = np.triu(np.ones_like(matriz_correlacao, dtype=bool))
sns.heatmap(matriz_correlacao, 
            mask=mask,
            annot=True, 
            fmt='.2f', 
            cmap='coolwarm', 
            center=0,
            square=True, 
            linewidths=0.5,
            cbar_kws={"shrink": 0.8},
            ax=ax)
plt.title('Mapa de Calor de Correlação - Features vs Target\n(Análise de Doença Cardíaca)', 
          fontsize=16, fontweight='bold', pad=20)

# Adicionar legenda explicativa
legenda_texto = (
    "LEGENDA DAS VARIÁVEIS:\n"
    "• age: Idade (anos)\n"
    "• trestbps: Pressão arterial em repouso (mm/HG)\n"
    "• chol: Colesterol sérico (mg/dl)\n"
    "• thalach: Frequência cardíaca máxima (bpm)\n"
    "• oldpeak: Depressão ST no exercício\n"
    "• sex: Sexo (0=Feminino, 1=Masculino)\n"
    "• cp: Tipo de dor no peito (0=Angina típica, 1=Angina atípica, 2=Não anginal, 3=Assintomática)\n"
    "• fbs: Glicemia em jejum (0=≤120, 1=>120)\n"
    "• restecg: ECG em repouso (0=Normal, 1=Anormal ST-T, 2=Hipertrofia)\n"
    "• exang: Angina no exercício (0=Não, 1=Sim)\n"
    "• slope: Inclinação ST (0=Ascendente, 1=Plana, 2=Descendente)\n"
    "• ca: Número de vasos principais (0-3)\n"
    "• thal: Talassemia (1=Normal, 2=Defeito fixo, 3=Defeito reversível)\n"
    "• target: Doença cardíaca (0=Ausente, 1=Presente)"
)

plt.figtext(0.02, 0.02, legenda_texto, fontsize=9, 
            verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.tight_layout()
plt.savefig('heatmap_correlacao.png', dpi=300, bbox_inches='tight')
print("Heatmap salvo como 'heatmap_correlacao.png'")
plt.show()

# Gráfico de barras das correlações mais importantes
fig, ax = plt.subplots(figsize=(14, 10))
top_correlacoes = correlacoes_target.head(15)
cores = ['red' if x < 0 else 'blue' for x in top_correlacoes.values]

# Criar labels descritivos
labels_descritivos = []
for var in top_correlacoes.index:
    desc = get_var_description(var)
    labels_descritivos.append(f"{var}\n({desc[:50]}...)")

ax.barh(range(len(top_correlacoes)), top_correlacoes.values, color=cores)
ax.set_yticks(range(len(top_correlacoes)))
ax.set_yticklabels(top_correlacoes.index, fontsize=9)
ax.set_xlabel('Correlação com Target (Presença de Doença Cardíaca)', fontsize=12, fontweight='bold')
ax.set_ylabel('Features', fontsize=12, fontweight='bold')
ax.set_title('Top 15 Features com Maior Correlação com Doença Cardíaca\n(Valor Absoluto)', 
          fontsize=14, fontweight='bold', pad=15)
ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
ax.grid(axis='x', alpha=0.3)

# Adicionar legenda de cores
legend_elements = [
    Patch(facecolor='blue', label='Correlação Positiva (aumenta risco)'),
    Patch(facecolor='red', label='Correlação Negativa (diminui risco)')
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

plt.tight_layout()
plt.savefig('correlacoes_target.png', dpi=300, bbox_inches='tight')
print("Gráfico de correlações salvo como 'correlacoes_target.png'")
plt.show()

# =============================================================================
# DIVISÃO DOS DADOS EM TREINO E TESTE
# =============================================================================
# Divisão 70/30 com estratificação para manter proporção de classes
X_train, X_test, y_train, y_test = train_test_split(
    X_final, 
    target, 
    test_size=0.3, 
    random_state=42, 
    stratify=target
)

print("=" * 80)
print("DIVISÃO DOS DADOS")
print("=" * 80)
print(f"Tamanho do conjunto de treino: {X_train.shape[0]} observações")
print(f"Tamanho do conjunto de teste: {X_test.shape[0]} observações")
print(f"Proporção de treino: {len(X_train)/len(df)*100:.1f}%")
print(f"Proporção de teste: {len(X_test)/len(df)*100:.1f}%")
print("\n")

# =============================================================================
# APLICAÇÃO DO MODELO DE REGRESSÃO LOGÍSTICA
# =============================================================================
modelo = LogisticRegression(random_state=42, max_iter=1000)

print("=" * 80)
print("TREINAMENTO DO MODELO")
print("=" * 80)
modelo.fit(X_train, y_train)
print("Modelo treinado com sucesso!")
print("\n")

y_pred = modelo.predict(X_test)
y_pred_proba = modelo.predict_proba(X_test)[:, 1]

# =============================================================================
# AVALIAÇÃO DO MODELO - MÉTRICAS IMPORTANTES PARA SAÚDE
# =============================================================================
acuracia = accuracy_score(y_test, y_pred)
precisao = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# Exibindo as métricas de forma organizada
print("=" * 80)
print("MÉTRICAS DE AVALIAÇÃO DO MODELO")
print("=" * 80)
print(f"Acurácia:  {acuracia:.4f} ({acuracia*100:.2f}%)")
print(f"Precisão:  {precisao:.4f} ({precisao*100:.2f}%)")
print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
print(f"F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
print("\n")

print("=" * 80)
print("RELATÓRIO DE CLASSIFICAÇÃO DETALHADO")
print("=" * 80)
print(classification_report(y_test, y_pred, target_names=['Sem Doença', 'Com Doença']))
print("\n")

matriz_confusao = confusion_matrix(y_test, y_pred)
print("=" * 80)
print("MATRIZ DE CONFUSÃO")
print("=" * 80)
print("Formato: [Verdadeiro Negativo  Falso Positivo]")
print("         [Falso Negativo      Verdadeiro Positivo]")
print("\n")
print(matriz_confusao)
print("\n")

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(matriz_confusao, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=['Sem Doença', 'Com Doença'],
            yticklabels=['Sem Doença', 'Com Doença'],
            ax=ax)
ax.set_ylabel('Valor Real', fontsize=12, fontweight='bold')
ax.set_xlabel('Valor Predito', fontsize=12, fontweight='bold')
ax.set_title('Matriz de Confusão - Modelo de Regressão Logística', 
          fontsize=14, fontweight='bold', pad=15)

# Adicionar legenda explicativa
legenda_texto = (
    "INTERPRETAÇÃO:\n"
    "• Verdadeiro Negativo (Superior Esquerda): Paciente sem doença, predito corretamente\n"
    "• Falso Positivo (Superior Direita): Paciente sem doença, mas predito com doença\n"
    "• Falso Negativo (Inferior Esquerda): Paciente com doença, mas predito sem doença\n"
    "• Verdadeiro Positivo (Inferior Direita): Paciente com doença, predito corretamente\n\n"
    "Em saúde, Falsos Negativos são críticos (não diagnosticar doença quando há)."
)

plt.figtext(0.02, 0.02, legenda_texto, fontsize=9, 
            verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

plt.tight_layout()
plt.savefig('matriz_confusao.png', dpi=300, bbox_inches='tight')
print("Matriz de confusão salva como 'matriz_confusao.png'")
plt.show()

# =============================================================================
# INTERPRETABILIDADE: ANÁLISE DOS COEFICIENTES DO MODELO
# =============================================================================
# Coeficientes positivos aumentam a probabilidade de doença, negativos diminuem
coeficientes = pd.DataFrame({
    'Feature': X_final.columns,
    'Coeficiente': modelo.coef_[0]
})
coeficientes['Abs_Coefficient'] = abs(coeficientes['Coeficiente'])
coeficientes = coeficientes.sort_values('Abs_Coefficient', ascending=False)

print("=" * 80)
print("TOP 15 FEATURES MAIS IMPORTANTES (por coeficiente)")
print("=" * 80)
print(coeficientes.head(15))
print("\n")

fig, ax = plt.subplots(figsize=(12, 10))
top_coef = coeficientes.head(15)
cores = ['red' if x < 0 else 'blue' for x in top_coef['Coeficiente'].values]

ax.barh(range(len(top_coef)), top_coef['Coeficiente'].values, color=cores)
ax.set_yticks(range(len(top_coef)))
ax.set_yticklabels(top_coef['Feature'].values, fontsize=9)
ax.set_xlabel('Coeficiente do Modelo (Impacto na Probabilidade de Doença)', fontsize=12, fontweight='bold')
ax.set_ylabel('Features', fontsize=12, fontweight='bold')
ax.set_title('Top 15 Features Mais Importantes no Modelo\n(Coeficientes da Regressão Logística)', 
          fontsize=14, fontweight='bold', pad=15)
ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
ax.grid(axis='x', alpha=0.3)

# Adicionar legenda de cores
legend_elements = [
    Patch(facecolor='blue', label='Coeficiente Positivo (aumenta probabilidade de doença)'),
    Patch(facecolor='red', label='Coeficiente Negativo (diminui probabilidade de doença)')
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

# Adicionar nota explicativa
nota_texto = (
    "INTERPRETAÇÃO:\n"
    "Valores maiores (em valor absoluto) indicam maior importância.\n"
    "Coeficientes positivos aumentam a probabilidade de doença cardíaca.\n"
    "Coeficientes negativos diminuem a probabilidade de doença cardíaca."
)

plt.figtext(0.02, 0.02, nota_texto, fontsize=9, 
            verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.tight_layout()
plt.savefig('coeficientes_modelo.png', dpi=300, bbox_inches='tight')
print("Gráfico de coeficientes salvo como 'coeficientes_modelo.png'")
plt.show()

print("=" * 80)
print("ANÁLISE CONCLUÍDA COM SUCESSO!")
print("=" * 80)

