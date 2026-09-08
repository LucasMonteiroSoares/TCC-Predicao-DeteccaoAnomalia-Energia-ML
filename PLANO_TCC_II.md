# Plano do TCC II

**Predição de Consumo de Energia Elétrica em Ambientes de Smart Campus Utilizando Redes Neurais LSTM**

No TCC I construímos o pipeline completo de pré-processamento e uma rede LSTM que prevê o consumo das próximas 24 horas de dois prédios universitários de Valladolid (Espanha), atingindo métricas equivalentes às do paper de referência. A entrega está em [`Documentos/`](Documentos/) (artigo e pôster).

Este documento é o roteiro do **TCC II**. Ele serve a dois públicos ao mesmo tempo: dá a visão geral do que queremos entregar e, em cada etapa, o detalhe técnico necessário para executar.

---

## Objetivos do TCC II

1. **Generalizar** o modelo para uma base brasileira real, coletada por nós (medidores da FCT), e medir o impacto de ter muito menos histórico disponível.
2. **Contextualizar** o desempenho do LSTM comparando-o com outros modelos de predição, como faz o paper de referência.
3. **Entregar detecção de anomalias** de consumo a partir dos resíduos do modelo — o diferencial do trabalho em relação ao TCC I.
4. **Refinar** o LSTM via ajuste de hiperparâmetros.

### Entregáveis

- Notebooks de pré-processamento e predição para a base da FCT.
- Tabela comparativa de modelos (LSTM, baseline, MLR, SVR, RF, XGBoost, SARIMA) nas três bases.
- Módulo de detecção de anomalias com múltiplas flags, avaliado quantitativamente.
- Tabela de experimentos de hiperparâmetros.
- Atualização do artigo com os novos resultados.

---

## Estado atual

Resultados já obtidos nos notebooks, comparados ao paper:

| | R² | RMSE | MAE | MAPE |
|---|---|---|---|---|
| **Prédio A** (nosso) | 0,8079 | 31,14 kWh | 18,40 kWh | **10,91 %** |
| **Prédio B** (nosso) ⚠️ | 0,7989 | 13,91 kWh | 8,71 kWh | **11,44 %** |
| Paper — LSTM | 0,79 | 32,26 kWh | 17,74 kWh | 10,18 % |
| Paper — XGBoost (melhor individual) | — | — | — | 8,83 % |
| Paper — ensemble (melhor geral) | — | — | — | 7,85 % |

⚠️ O resultado do Prédio B está sob suspeita — ver [Dívidas técnicas](#dívidas-técnicas-conhecidas).

**Pipeline atual:** `TCC_DADOS.ipynb` (limpeza + features) → `db_building_{A,B}_features.csv` → `TCC_LSTM_2019_A.ipynb` / `TCC_LSTM_2019_B .ipynb` (janela 25h → 24h, split 2016–2018 / teste 2019).

---

## Insumos necessários

Levantar antes de começar a Etapa 2 — ela não anda sem isso:

- [ ] **Latitude e longitude do campus da FCT**, para a consulta à NASA POWER.
- [ ] **Calendário acadêmico** cobrindo 30/01/2025 → 10/06/2025: início e fim de semestre, recessos, feriados locais e emendas. É o que vai gerar a coluna `HOLIDAY`, complementado pelos feriados nacionais brasileiros.
- [ ] **Confirmar o que os três medidores medem** e se `Geral ≈ Ala A + Ala B`. Se bater, é uma boa validação da base; se não bater, precisamos entender o que mais está pendurado no Geral.

---

## Etapa 1 — Mediana histórica em células separadas

**Objetivo.** Deixar o baseline comparativo legível e no mesmo padrão didático do resto do notebook.

**Situação.** Hoje o baseline "Heurística por Mediana Histórica" é a **última célula** de [`TCC_LSTM_2019_A.ipynb`](Notebooks/TCC_LSTM_2019_A.ipynb) e faz sete coisas de uma vez: calcula o perfil, gera as previsões, calcula métricas, imprime a tabela comparativa e monta três figuras. Destoa de todas as seções anteriores, que são markdown explicativo + célula de código curta.

**O que fazer.** Quebrar em uma nova seção numerada, seguindo o padrão das Seções 1–12:

| Célula | Conteúdo |
|---|---|
| Markdown | Título da seção + por que mediana e não média (robustez a picos), e que pergunta o baseline responde |
| Código | Perfil mediano por `(hora, dia_da_semana)` sobre o treino |
| Markdown | Como o perfil vira previsão de 24 h para cada janela de teste |
| Código | Geração de `baseline_preds` |
| Código | Métricas do baseline (R², RMSE, MAE, MAPE) |
| Código | Tabela comparativa LSTM × Baseline + melhoria relativa |
| Markdown | Como ler os gráficos |
| Código | Gráfico da série completa |
| Código | Zoom de 7 dias |
| Código | Histograma de erros + MAE por hora do horizonte |

Depois **replicar em** [`TCC_LSTM_2019_B .ipynb`](Notebooks/TCC_LSTM_2019_B%20.ipynb), que hoje não tem essa seção.

**⚠️ Atenção.**
- O loop atual é `O(n_janelas × 24)` em Python puro — cerca de **209 mil iterações** com um `perfil_mediana.get()` cada. Ao quebrar, vale trocar por um merge vetorizado (construir os timestamps futuros com `pd.date_range` e fazer um único `map`/`merge` no perfil).
- Os `plt.savefig(...)` gravam PNGs soltos no diretório do notebook. Decidir se vão para uma pasta `figuras/` e criar um `.gitignore` — hoje o repositório não tem nenhum.

**✅ Concluído quando.** Os dois notebooks têm a seção quebrada, rodam de ponta a ponta, e a tabela LSTM × Baseline sai igual à de antes.

---

## Etapa 2 — Base brasileira (FCT) com o nosso LSTM

**Objetivo.** Rodar o LSTM que já construímos sobre dados reais coletados por nós, e medir honestamente o efeito de ter muito menos histórico.

**Estrutura.** Dois notebooks novos e dedicados — **`TCC_DADOS_BR.ipynb`** e **`TCC_LSTM_BR.ipynb`** — espelhando a estrutura e o estilo dos atuais. O formato da base é diferente demais para caber nos notebooks existentes sem sujá-los.

### O que temos

| Medidor | Período útil | Dias | Amostras 5 min | ≈ Horas |
|---|---|---|---|---|
| Geral | 30/01 → 09/06/2025 | 128 | ~36.300 | **~3.000** |
| Ala A | 12/02 → 10/06/2025 | 119 | ~33.900 | ~2.850 |
| Ala B | 12/02 → 10/06/2025 | 119 | ~33.900 | ~2.850 |

Colunas: `Data;Hora;Dem.Ativa(kW);Dem.Reat.(kVAr);Tensão(kV);Corrente(A);Fat.Pot.;Fat.Carga(%)`, separador `;`, decimal com vírgula, data `dd/mm/aaaa`.

A base é limpa: os zeros são quase todos um bloco inicial (medidor antes de entrar em operação) e os `null` estão todos no final. Só **12 zeros dispersos** no meio da série da Ala A.

### Pré-processamento (`TCC_DADOS_BR.ipynb`)

1. Ler com `sep=';'`, `decimal=','`, `dayfirst=True`; juntar `Data` + `Hora` num índice datetime.
2. Cortar o bloco de zeros inicial e o de `null` final, usando os períodos úteis da tabela acima.
3. Parsear `Fat.Pot.` — vem como `1,000i` / `0,996c`: separar o valor numérico da indicação indutivo/capacitivo (uma coluna binária).
4. Descartar `Tensão(kV)` — fica praticamente constante em 0,4 kV, não informa nada.
5. **Reamostrar de 5 min para horário**: a média da `Dem.Ativa(kW)` dentro da hora é a energia em kWh daquela hora. Assim `ENERGY` fica com a mesma semântica de Valladolid.
6. **Clima via NASA POWER**, endpoint diário `/api/temporal/daily/point` com a lat/lon da FCT, propagado para horário com `ffill` — exatamente o que o `TCC_DADOS.ipynb` já faz com as `colunas_diarias`. A base de Valladolid é NASA POWER também, então as features ficam diretamente comparáveis.
   - ⚠️ Confirmar os nomes atuais dos parâmetros: `PRECTOT` virou `PRECTOTCORR`, e `ALLSKY` deve ser `ALLSKY_SFC_LW_DWN`. Se `HDD18_3` / `CDD0` / `CDD10` não vierem prontos da API, derivar de `T2M`.
7. **`HOLIDAY`** a partir do calendário acadêmico + feriados nacionais. Vale considerar mais granularidade que Valladolid (que só tem 0/1): dia letivo, recesso, feriado e fim de semana são regimes de consumo bem diferentes num campus.
8. Features de calendário seno/cosseno, reaproveitando o código do `TCC_DADOS.ipynb`.

### Modelagem (`TCC_LSTM_BR.ipynb`)

Reaproveitar `create_sequences` e `inverse_transform_target` sem alteração. Muda só o que a base exige:

- **Split diferente.** Não existe "2016–2018 / 2019". Usar corte cronológico ~70/15/15: treino ≈ 30/01–30/04, validação ≈ maio, teste ≈ 16/05–09/06. Continua valendo a regra de nunca embaralhar e de fazer `fit` do scaler só no treino.
- **Remover `month_sin` / `month_cos`.** São apenas 5 meses, e os meses do teste nunca aparecem no treino — a feature vira ruído puro.
- **Adicionar as variáveis elétricas** que Valladolid não tem: reativa, corrente e fator de potência. São seguras como entrada, porque a janela deslizante só enxerga o passado.

**⚠️ Atenção principal.** São **~3.000 horas** contra **26.304 horas** de treino em Valladolid — cerca de **11 %**. Métricas piores são o resultado esperado, e isso é um **achado legítimo do TCC** ("quanto de histórico é necessário para o modelo funcionar"), não um fracasso. Documentar a diferença de tamanho explicitamente e discutir no texto. Quatro meses também não cobrem sazonalidade anual nenhuma.

**✅ Concluído quando.** Existir uma tabela FCT × Valladolid com as mesmas quatro métricas e uma análise escrita do efeito do volume de dados.

---

## Etapa 3 — Outros modelos para comparação

**Objetivo.** Situar o LSTM entre alternativas, como o paper faz.

**Modelos.** Alinhar com o paper de referência: **MLR, SVR, Random Forest e XGBoost**, mais dois que já teremos de graça — o **baseline de mediana** da Etapa 1 e o **SARIMA** da Etapa 4.

**⚠️ Atenção.**
- São modelos não-sequenciais. Ou achatar a janela `(n, 25, 12) → (n, 300)`, ou montar uma tabela de lag features. Para as 24 saídas, usar `MultiOutputRegressor` (o XGBoost recente tem multi-output nativo).
- Nesta ordem, a comparação acontece contra um LSTM **ainda não tunado** — o ajuste de hiperparâmetros é a Etapa 5. Registrar essa ressalva na tabela e **refazer a comparação ao fim da Etapa 5**, senão a conclusão fica injusta com o LSTM.
- Todos os modelos precisam ver exatamente o mesmo split e o mesmo conjunto de features, senão a comparação não vale.

**✅ Concluído quando.** Existir uma tabela única (modelo × R² / RMSE / MAE / MAPE) para Valladolid A, Valladolid B e FCT.

---

## Etapa 4 — Detecção de anomalias

**Objetivo.** Sinalizar consumo anormal a partir do erro do modelo. É o diferencial do TCC II.

**Ideia central.** O resíduo (real − previsto) do conjunto de teste carrega o que o modelo não conseguiu explicar. Consumo anômalo aparece como resíduo grande e **persistente**.

### Métodos

- **Z-Score robusto** — usar **mediana e MAD** no lugar de média e desvio padrão. Esta é a resposta direta ao problema do ruído: média e desvio são contaminados pelas próprias anomalias que queremos encontrar, então um outlier grande aumenta o limiar e se esconde sozinho. Mediana e MAD não sofrem disso.
- **IQR** como critério paralelo: resíduo fora de `[Q1 − 1,5·IQR, Q3 + 1,5·IQR]`.
- **Janela de 3–4 h com exigência de persistência** — só marcar anomalia se, por exemplo, 3 das 4 horas da janela ultrapassarem o limiar. É o segundo anti-ruído: mata o pico isolado de uma hora, que quase sempre é erro de medição e não evento real.
- **SARIMA / SARIMAX** com sazonalidade 24 sobre a série horária, como detector independente — e, de quebra, como mais um modelo da Etapa 3.

### Múltiplas flags

Combinar quatro sinais e confirmar a anomalia quando **≥ 2 concordarem** na mesma janela:

| Flag | Origem |
|---|---|
| A | Z-score robusto do resíduo do LSTM |
| B | IQR do resíduo do LSTM |
| C | Desvio do perfil de mediana histórica — **reaproveita direto a Etapa 1** |
| D | Resíduo do SARIMA |

A flag C é o encaixe bonito do trabalho: o baseline que construímos para comparação vira detector independente, sem custo adicional.

**⚠️ Atenção — sem isso o capítulo não fecha.** Não existe rótulo de anomalia na base, então não há como medir se o detector funciona. Precisamos **injetar anomalias sintéticas** no conjunto de teste (pico isolado, degrau sustentado, queda a zero, deriva lenta) e reportar **precision / recall / F1 por tipo de anomalia**. É o que dá rigor à seção — sem isso só sobram gráficos bonitos e nenhuma evidência.

**✅ Concluído quando.** Houver a matriz de flags, a avaliação contra as anomalias sintéticas, e um gráfico da série de teste com as janelas anômalas destacadas.

---

## Etapa 5 — Ajuste de hiperparâmetros do LSTM

**Objetivo.** Extrair o melhor do modelo que já temos.

**Espaço de busca.**

| Hiperparâmetro | Atual | Testar |
|---|---|---|
| `units` | 128 → 64 | 64 / 128 / 256 |
| Camadas LSTM | 2 | 1 / 2 / 3 |
| `dropout` | 0,2 | 0,1 / 0,2 / 0,3 |
| `learning_rate` | 1e-4 | 1e-4 / 5e-4 / 1e-3 |
| `batch_size` | 16 | 16 / 32 / 64 |
| **`N_LAGS`** | **25** | **25 / 48 / 168** |

O `N_LAGS = 25` veio do ACF/PACF do paper. Testar 48 h e uma semana inteira (168 h) é a variação de menor custo e maior potencial da lista — o modelo passaria a enxergar o ciclo semanal inteiro dentro da janela.

Usar busca aleatória ou KerasTuner, e registrar **todas** as execuções numa tabela (não só a vencedora — a tabela vira material do artigo).

**⚠️ Atenção crítica.** Tunar **somente contra a validação**, nunca contra 2019. O `validation_split=0.1` atual já reserva os últimos 10 % do treino (fim de 2018), o que é adequado — manter. Se escolhermos hiperparâmetro olhando o teste, o MAPE reportado deixa de significar qualquer coisa.

**⚠️ Atenção.** `batch_size=16` com 26 mil amostras deixa o treino lento. Se subir o batch, subir o `learning_rate` junto.

**✅ Concluído quando.** A tabela de execuções existir e a Etapa 3 tiver sido refeita com o LSTM vencedor.

---

## Etapa 6 — Explorar próximos passos

Candidatos, em ordem de interesse:

- **Transfer learning Valladolid → FCT.** Pré-treinar nas 26 mil horas espanholas e fazer fine-tuning nas ~3 mil horas brasileiras. É a resposta mais direta ao problema de volume de dados da Etapa 2 e seria a contribuição mais forte do TCC II — a pergunta "dá para aproveitar um modelo treinado em outro prédio, em outro país, para um campus com pouco histórico?" é interessante por si só.
- **Ensemble** combinando os melhores modelos (o `meanBest` do paper, que foi o melhor resultado deles: MAPE 7,85 %).
- **Previsão probabilística** — prever intervalos em vez de um único valor, o que casa muito bem com detecção de anomalias (anomalia = valor fora do intervalo previsto).
- **Arquiteturas com atenção** / Transformer para séries temporais.
- **Dashboard** de monitoramento com as anomalias sinalizadas.

---

## Dívidas técnicas conhecidas

Não estão na numeração das etapas, mas afetam os resultados:

- **⚠️ Limiar `ENERGY < 50` no Prédio B.** Em `TCC_DADOS.ipynb` esse filtro remove "erros de medição", mas foi calibrado para o Prédio A. No Prédio B ele apaga **~22 mil registros — metade da série** — e interpola tudo por cima, porque o consumo base do prédio é menor. O próprio notebook tem um comentário reconhecendo que o limiar do B ainda não foi decidido. **Isso põe em dúvida o MAPE de 11,44 % do Prédio B**, que provavelmente está medindo uma série majoritariamente interpolada. Resolver antes de usar o Prédio B em qualquer comparação da Etapa 3.
- **Caminhos relativos.** Os notebooks fazem `read_csv('db_building_A_features.csv')`, mas os CSVs vivem em `Base Principal - Valladolid/`.
- **Alternância A/B por comentário.** Trocar de prédio exige comentar/descomentar linhas em pontos diferentes do notebook — fácil de errar e rodar meio A, meio B.
- **Notebooks versionados com as saídas** (imagens em base64), o que incha os diffs. Avaliar limpar as saídas antes de commitar.
- **Espaço no nome** de `TCC_LSTM_2019_B .ipynb`.

---

## Referência

Mariano-Hernández et al. (2021) — previsão de consumo em dois prédios universitários de Valladolid, fonte da base principal e das decisões metodológicas herdadas (janela de 25 lags a partir do ACF/PACF, horizonte day-ahead de 24 h, estratégia Direct Multi-Step, features climáticas selecionadas por Random Forest, MAPE como métrica principal de comparação).
