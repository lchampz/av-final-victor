# Legenda Completa das Variáveis - Dataset Heart Disease Statlog

Este documento fornece uma explicação detalhada de todas as variáveis presentes no dataset de análise de doença cardíaca.

## Variáveis Numéricas

### age

- **Descrição:** Idade do paciente em anos
- **Tipo:** Numérico contínuo
- **Unidade:** Anos

### trestbps

- **Descrição:** Pressão arterial sistólica do paciente em repouso
- **Tipo:** Numérico contínuo
- **Unidade:** mm/HG (milímetros de mercúrio)

### chol

- **Descrição:** Colesterol sérico (nível de colesterol no sangue)
- **Tipo:** Numérico contínuo
- **Unidade:** mg/dl (miligramas por decilitro)

### thalach

- **Descrição:** Frequência cardíaca máxima alcançada durante teste de exercício
- **Tipo:** Numérico contínuo
- **Unidade:** bpm (batimentos por minuto)

### oldpeak

- **Descrição:** Depressão do segmento ST induzida por exercício em relação ao estado de repouso
- **Tipo:** Numérico contínuo
- **Unidade:** Medida relativa (diferença em relação ao repouso)

## Variáveis Categóricas (Após One-Hot Encoding)

### sex

**Sexo do paciente:**

- `sex_0`: Feminino
- `sex_1`: Masculino

### cp (Chest Pain Type)

**Tipo de dor no peito experimentada pelo paciente:**

- `cp_0`: Angina típica (dor no peito característica de problemas cardíacos)
- `cp_1`: Angina atípica (dor não característica)
- `cp_2`: Dor não anginal (dor não relacionada ao coração)
- `cp_3`: Assintomática (sem dor no peito)

### fbs (Fasting Blood Sugar)

**Níveis de açúcar no sangue em jejum:**

- `fbs_0`: Glicemia em jejum ≤ 120 mg/dl (normal)
- `fbs_1`: Glicemia em jejum > 120 mg/dl (elevada)

### restecg (Resting Electrocardiographic Results)

**Resultado do eletrocardiograma em repouso:**

- `restecg_0`: Normal
- `restecg_1`: Anormalidade da onda ST-T (inversões da onda T e/ou elevação ou depressão do segmento ST > 0.05 mV)
- `restecg_2`: Hipertrofia ventricular esquerda provável ou definitiva (critérios de Estes)

### exang (Exercise Induced Angina)

**Angina induzida por exercício:**

- `exang_0`: Não (sem angina durante exercício)
- `exang_1`: Sim (angina presente durante exercício)

### slope

**Inclinação do segmento ST durante o pico do exercício:**

- `slope_0`: Ascendente (up sloping)
- `slope_1`: Plana (flat)
- `slope_2`: Descendente (down sloping)

### ca

**Número de vasos sanguíneos principais (0-3) coloridos por fluoroscopia:**

- `ca_0`: Nenhum vaso principal afetado
- `ca_1`: 1 vaso principal afetado
- `ca_2`: 2 vasos principais afetados
- `ca_3`: 3 vasos principais afetados

### thal (Thalassemia)

**Distúrbio sanguíneo chamado talassemia:**

- `thal_1`: Fluxo sanguíneo normal
- `thal_2`: Defeito fixo (sem fluxo sanguíneo em alguma parte do coração)
- `thal_3`: Defeito reversível (fluxo sanguíneo observado mas não normal)

## Variável Target

### target

**Presença de doença cardíaca (variável dependente):**

- `0`: Ausência de doença cardíaca (paciente normal)
- `1`: Presença de doença cardíaca (paciente com doença)

## Observações Importantes

1. **One-Hot Encoding:** As variáveis categóricas originais foram transformadas em múltiplas variáveis binárias (dummy variables) através do processo de one-hot encoding. Por exemplo, `cp` (que tinha 4 categorias) virou 4 variáveis: `cp_0`, `cp_1`, `cp_2`, `cp_3`.

2. **Correlações Perfeitas:** As variáveis dummy de uma mesma categoria original terão correlação negativa perfeita (ex: `sex_0` e `sex_1` têm correlação -1.00), pois são mutuamente exclusivas.

3. **Interpretação Clínica:**

   - Valores positivos de correlação com `target` indicam que a variável está associada a maior probabilidade de doença cardíaca
   - Valores negativos de correlação com `target` indicam que a variável está associada a menor probabilidade de doença cardíaca

4. **Contexto Médico:** Este dataset é usado para predição de doença cardíaca baseada em características clínicas e de exames. O modelo ajuda a identificar fatores de risco importantes.
