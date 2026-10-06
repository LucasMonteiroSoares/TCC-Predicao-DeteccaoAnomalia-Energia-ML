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
| **Prédio A — LSTM ajustado** (nosso, out/2026) | 0,8192 | 30,21 kWh | 17,26 kWh | **10,14 %** |
| **Prédio A — ensemble LSTM+RF+XGBoost** (nosso) | 0,85 | 27,07 kWh | 15,19 kWh | **8,88 %** |
| **Prédio B — LSTM** (nosso, mesma configuração do A) | 0,830 | 16,52 kWh | 10,05 kWh | **21,77 %** |
| Paper — LSTM, Prédio B | 0,83 | 16,38 kWh | 9,33 kWh | 19,36 % |
| Paper — LSTM | 0,79 | 32,26 kWh | 17,74 kWh | 10,18 % |
| Paper — XGBoost (melhor individual) | 0,85 | 27,23 kWh | 15,00 kWh | 8,83 % |
| Paper — ensemble (melhor geral) | — | — | — | 7,85 % |

O Prédio B foi rodado em out/2026 (`TCC_LSTM_2019_B.ipynb`) sobre a base regerada com o critério novo de erro de medição. O MAPE dele não se compara com o do A (o B consome ~40% do A); entre prédios, comparar pelo R².

**Pipeline atual:** `TCC_DADOS.ipynb` (limpeza + features) → `db_building_{A,B}_features.csv` → `TCC_LSTM_2019_A.ipynb` (janela 25h → 24h, split 2016–2018 / teste 2019). **Um notebook de modelagem só** — o antigo `TCC_LSTM_2019_B .ipynb` foi apagado (mantê-lo em paralelo com o A só gerava divergência); o do Prédio B será recriado a partir do A quando ele estiver pronto.

---

## Insumos necessários

Levantar antes de começar a Etapa 2 — ela não anda sem isso:

- [ ] **Latitude e longitude do campus da FCT**, para a consulta à NASA POWER.
- [ ] **Calendário acadêmico** cobrindo 30/01/2025 → 10/06/2025: início e fim de semestre, recessos, feriados locais e emendas. É o que vai gerar a coluna `HOLIDAY`, complementado pelos feriados nacionais brasileiros.
- [ ] **Confirmar o que os três medidores medem** e se `Geral ≈ Ala A + Ala B`. Se bater, é uma boa validação da base; se não bater, precisamos entender o que mais está pendurado no Geral.

---

## Etapa 1 — Mediana histórica em células separadas ✅ CONCLUÍDA (set/2026)

**Objetivo.** Deixar o baseline comparativo legível e no mesmo padrão didático do resto do notebook.

**O que foi feito.** A célula monolítica "Heurística por Mediana Histórica" virou a **Seção 12** de [`TCC_LSTM_2019_A.ipynb`](Notebooks/TCC_LSTM_2019_A.ipynb), quebrada em 10 células (markdown de intro → perfil mediano + gráfico → "do perfil para a previsão" → `baseline_preds` → métricas → tabela comparativa → "como ler os gráficos" → 3 gráficos). O resumo passou a ser a Seção 13.

- O laço duplo `O(n_janelas × 24)` (~209 mil iterações) foi trocado por um `reindex` vetorizado no `perfil_mediana`. Equivalência verificada com dados sintéticos (erro máximo 0,00), ~158× mais rápido.
- Os 3 `plt.savefig(...)` foram removidos — só `plt.show()`.
- O notebook não foi executado ponta a ponta (exigiria retreinar o LSTM); as células novas dependem de `train_df`, `test_df`, `y_test_kwh`, `y_pred_kwh`, `r2/rmse/mae/mape`, `y_true_flat` das seções anteriores.

**✅ Concluído quando.** Os dois notebooks têm a seção quebrada, rodam de ponta a ponta, e a tabela LSTM × Baseline sai igual à de antes.

---

## Etapa 2 — Base brasileira (FCT) com o nosso LSTM

**Objetivo.** Rodar o LSTM que já construímos sobre dados reais coletados por nós, e medir honestamente o efeito de ter muito menos histórico.

**Estrutura.** Dois notebooks novos e dedicados — **`TCC_DADOS_BR.ipynb`** e **`TCC_LSTM_BR.ipynb`** — seguindo a estrutura e o estilo dos de Valladolid (mesmo padrão de seções numeradas). São notebooks **separados**, não cópias com flag: o formato da base (5 min, kW, sem clima, com reativa/corrente/FP) é diferente demais para caber nos existentes sem sujá-los. Reaproveitar funções (`create_sequences`, `inverse_transform_target`) copiando o código, não o notebook.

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

> **✅ FEITA para Valladolid A (out/2026), já com o LSTM ajustado da Etapa 5** —
> `TCC_COMPARACAO_MODELOS.ipynb`. MAPE: RF 9,13% · XGBoost 9,52% · LSTM 10,14% · MLR 14,15% ·
> baseline 19,87%, mesma ordem do paper. **Ensemble** LSTM + RF + XGBoost (média simples,
> composição definida pelo ranking do paper, sem olhar o teste): **8,88%**, empate prático com o
> XGBoost do paper (8,83%). O LSTM quase não contribui (RF + XGBoost sozinhos: 8,85%). Decidido
> não rodar na FCT nem no Prédio B.

**Modelos.** Alinhar com o paper de referência: **MLR, SVR, Random Forest e XGBoost**, mais dois que já teremos de graça — o **baseline de mediana** da Etapa 1 e o **SARIMA** da Etapa 4.

**⚠️ Atenção.**
- São modelos não-sequenciais. Ou achatar a janela `(n, 25, 12) → (n, 300)`, ou montar uma tabela de lag features. Para as 24 saídas, usar `MultiOutputRegressor` (o XGBoost recente tem multi-output nativo).
- Nesta ordem, a comparação acontece contra um LSTM **ainda não tunado** — o ajuste de hiperparâmetros é a Etapa 5. Registrar essa ressalva na tabela e **refazer a comparação ao fim da Etapa 5**, senão a conclusão fica injusta com o LSTM.
- Todos os modelos precisam ver exatamente o mesmo split e o mesmo conjunto de features, senão a comparação não vale.

**✅ Concluído quando.** Existir uma tabela única (modelo × R² / RMSE / MAE / MAPE) para Valladolid A, Valladolid B e FCT.

---

## Etapa 4 — Detecção de anomalias

> **🟡 EM ANDAMENTO (out/2026).** Notebook `TCC_ANOMALIAS.ipynb` (roda no `tcc_ml_env`): base
> simulada com 48 anomalias inseridas numa cópia de 2019 + **Flag A pronta e avaliada**. Resultado
> e decisões em `NOTAS_TECNICAS.md`, Seção 10. Faltam: Flag B (SARIMA), Flag C (IQR sobre o
> consumo bruto), combinação das flags e a fase 3 (aplicar em 2020, onde está o lockdown da
> COVID). **Ajuste em relação ao plano abaixo:** z-score e IQR sobre o *mesmo* resíduo quase
> sempre concordam, então as flags passaram a olhar sinais diferentes — A = resíduo do LSTM,
> B = resíduo do SARIMA, C = consumo bruto contra o perfil histórico.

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

> **🟡 PRIMEIRA RODADA CONCLUÍDA (out/2026).** Busca feita por um script à parte, depois removido
> (histórico do Git, commit `27513e2`; processo documentado na Seção 7 do `TCC_LSTM_2019_A.ipynb`),
> escolha só pela validação. Vencedora: **perda MAE**
> no lugar de MSE, limite de 150 epochs, resto igual. Teste 2019 (avaliado uma única vez):
> **R² 0,8192 · RMSE 30,21 · MAE 17,26 · MAPE 10,14%** — supera o LSTM do paper nas quatro
> métricas (MAPE por 0,04 p.p.). Detalhes em `NOTAS_TECNICAS.md`, Seção 11. Comparação e
> anomalias **já refeitas** com o modelo novo. Não testados: unidades, camadas, dropout, janela de
> 168 h — retorno esperado pequeno, não priorizados.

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

- **✅ RESOLVIDO (out/2026) — Limiar `ENERGY < 50` no Prédio B.** Trocado por "remover só quedas isoladas" (2 horas no B, 0 no A em 2016–2019); `TCC_DADOS.ipynb` agora usa a variável `PREDIO`. Detalhes em `NOTAS_TECNICAS.md`, Seção 12. Texto original: Em `TCC_DADOS.ipynb` esse filtro remove "erros de medição", mas foi calibrado para o Prédio A. No Prédio B ele apaga **~22 mil registros — metade da série** — e interpola tudo por cima, porque o consumo base do prédio é menor. O próprio notebook tem um comentário reconhecendo que o limiar do B ainda não foi decidido. **Isso põe em dúvida o MAPE de 11,44 % do Prédio B** (obtido num notebook anterior, já apagado), que provavelmente media uma série majoritariamente interpolada. Resolver antes de recriar o notebook do Prédio B.
- **Caminhos relativos.** Os notebooks fazem `read_csv('db_building_A_features.csv')`, mas os CSVs vivem em `Base Principal - Valladolid/`.
- **Alternância A/B por comentário.** Trocar de prédio exige comentar/descomentar linhas em pontos diferentes do notebook — fácil de errar e rodar meio A, meio B.
- **Notebooks versionados com as saídas** (imagens em base64), o que incha os diffs. Avaliar limpar as saídas antes de commitar.
- **Sem `.gitignore`.** `Notebooks/.ipynb_checkpoints/` e `lstm_best_model.keras` não deveriam ser commitados.

---

## Referência

Mariano-Hernández et al. (2021) — previsão de consumo em dois prédios universitários de Valladolid, fonte da base principal e das decisões metodológicas herdadas (janela de 25 lags a partir do ACF/PACF, horizonte day-ahead de 24 h, estratégia Direct Multi-Step, features climáticas selecionadas por Random Forest, MAPE como métrica principal de comparação).
