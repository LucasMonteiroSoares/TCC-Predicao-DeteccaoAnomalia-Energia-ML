# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Idioma

Este é um TCC de graduação brasileiro. **Todo conteúdo de notebooks (markdown, comentários, prints, títulos de gráfico) é escrito em português.** Mantenha esse padrão ao editar. As respostas ao usuário no chat também em português.

## Roteiro atual

Dois documentos na raiz, **leia os dois antes de começar qualquer tarefa nova** e mantenha atualizados:

- [PLANO_TCC_II.md](PLANO_TCC_II.md) — **o que falta fazer**: objetivos, as 6 etapas com detalhe de execução, insumos pendentes e dívidas técnicas.
- [NOTAS_TECNICAS.md](NOTAS_TECNICAS.md) — **o que já foi feito e o que aprendemos**: o que cada medidor da base brasileira mede, os problemas de integridade detectados (e por que as Alas foram descartadas), as decisões de modelagem com a evidência de cada uma, e as armadilhas técnicas que já custaram tempo.

## O que é este repositório

TCC: **"Predição de Consumo de Energia Elétrica em Ambientes de Smart Campus Utilizando Redes Neurais LSTM"**. Não há código de aplicação — o repositório é um conjunto de **notebooks Jupyter** + bases de dados + documentos. A entrega da fase anterior (TCC I) está em `Documentos/` (artigo + pôster). A fase atual (TCC II) expande o modelo e adiciona detecção de anomalias.

Não há build, lint ou testes. O "teste" é rodar o notebook de ponta a ponta e comparar as métricas (MAPE/RMSE/MAE/R²) com o paper de referência.

## Ambiente

- Conda env local: `tcc_env` (nome visto nos outputs). Python 3.10 (versão registrada nos notebooks; o TensorFlow 2.10 não tem wheel para 3.12).
- **TensorFlow 2.10** (versão fixa — a API `tensorflow.keras` e `input_shape` no `LSTM` dependem disso; não "modernize" para Keras 3 sem o usuário pedir).
- Instalação usada nos notebooks: `%pip install tensorflow scikit-learn pandas numpy matplotlib seaborn`
- Os notebooks foram rodados em máquinas diferentes (Anaconda em `C:\` e `D:\`, e Colab para `TCC_DADOS`). Caminhos de arquivo nos notebooks são **relativos ao diretório do notebook** (`Notebooks/`), mas os CSVs de dados moram em `Base Principal - Valladolid/`. Ao rodar, copie/aponte os CSVs para junto do notebook ou ajuste o path.
- Os notebooks são versionados **com as saídas** (incluindo imagens base64 grandes). Ao inspecionar via `Read`, saídas grandes aparecem truncadas.

## Pipeline de dados (ordem de execução)

1. **`Notebooks/TCC_DADOS.ipynb`** — pré-processamento. Lê `db_building_A.csv` ou `db_building_B.csv`, escolhido pela variável **`PREDIO`** no topo (ela controla também os nomes dos arquivos exportados — antes eram linhas comentadas separadas e o notebook chegou a ler o B e gravar com o nome do A). Faz: remoção de duplicatas de timestamp (horário de verão europeu → média dos 2 valores), reindex horário completo (2016-01-01 → 2020-12-31), interpolação temporal das contínuas + ffill das diárias, remoção de "erros de medição" = **só quedas isoladas** (hora abaixo de metade das duas vizinhas e de metade da mediana das 25 h ao redor; out/2026 — antes era `ENERGY < 50`), e criação de features de calendário (`hour`, `day_of_week`, `month`, `is_weekend` + codificação cíclica seno/cosseno). Exporta `*_clean.csv` e `*_features.csv`.
2. **`Notebooks/TCC_LSTM_2019_A.ipynb`** — notebook de modelagem **de referência** (Prédio A). **`Notebooks/TCC_LSTM_2019_B.ipynb`** — o mesmo modelo no Prédio B (recriado em out/2026 a partir do A, a pedido dos autores; ver seção abaixo).
3. **`Notebooks/TCC_COMPARACAO_MODELOS.ipynb`** e **`Notebooks/TCC_ANOMALIAS.ipynb`** — rodam no ambiente **`tcc_ml_env`** (kernel "TCC (ML classico)"), que não tem TensorFlow; o `tcc_env` tem scipy incompatível com statsmodels/`LinearRegression`. O LSTM entra neles por CSV, gerado pelo `Notebooks/exportar_previsoes_lstm.py` rodado no `tcc_env` (`--energia` para prever sobre uma série alterada, como a de anomalias simuladas; `--ano 2020` para prever outro ano). Para executar esses notebooks via nbconvert: `jupyter nbconvert` do `tcc_env` (o `tcc_ml_env` não tem nbconvert) — o kernel certo vem do metadata do notebook.

### Dois notebooks de modelagem: o A é a referência, o B é cópia dele

O `TCC_LSTM_2019_B.ipynb` já tinha existido e foi apagado em set/2026 porque ficava sempre
desatualizado em relação ao A. Em out/2026, com o A concluído (Etapa 5), os autores **decidiram
recriá-lo** para ter os resultados dos dois prédios salvos em notebooks separados.

- **Todo desenvolvimento acontece no A.** O B não recebe mudanças próprias de modelagem.
- O B é o A com **apenas estas diferenças**: título e célula "Sobre este notebook"; `read_csv` de
  `db_building_B_features.csv`; `ModelCheckpoint('lstm_best_model_B.keras')` (para **não
  sobrescrever** o `lstm_best_model.keras` do A, que o `exportar_previsoes_lstm.py` usa); valores
  de referência do paper do Building 2 (LSTM 0,83 · 16,38 · 9,33 · 19,36%; CNN 16,96%; ensemble
  C4 15,14%); texto da Seção 7 dizendo que os hiperparâmetros vieram do A (sem a célula longa da
  busca); item 5 do resumo; e o parágrafo de resultados do B no resumo.
- **Se o A mudar, o B precisa ser refeito** com a mesma mudança — a forma mais segura é regerar o B
  a partir do A aplicando só a lista acima. Avisar o usuário quando uma mudança no A deixar o B
  desatualizado.
- Fora isso, continua valendo: **não duplicar código em outros notebooks**; para rodar algo nos
  dois prédios num notebook só, parametrizar (ex.: `PREDIO = 'A'`).
- No `TCC_DADOS.ipynb` o prédio é escolhido pela variável `PREDIO`.

## Convenções do modelo LSTM (não quebrar sem motivo)

- **Split temporal, nunca embaralhado**: treino = 2016–2018, teste = 2019 (`shuffle=False` no `fit`, `validation_split=0.1` pega os últimos 10% do treino).
- **`MinMaxScaler` com `fit` só no treino** (`fit_transform` no treino, `transform` no teste) — evitar data leakage. O teste pode ficar levemente fora de [0,1], é esperado.
- `FEATURE_COLS` é reordenado para **`ENERGY` no índice 0** (`TARGET_IDX = 0`); a desnormalização (`inverse_transform_target`) depende disso.
- Janela deslizante: **`N_LAGS = 25`** (histórico), **`N_AHEAD = 24`** (previsão), estratégia **Direct Multi-Step** (Dense de 24 saídas, prevê o dia inteiro de uma vez).
- Features de entrada seguem o paper: climáticas `T2M, T2M_MAX, ALLSKY` + calendário cíclico + `is_weekend, HOLIDAY` + `ENERGY`.
- Arquitetura atual: `LSTM(128, return_sequences=True)` → `Dropout(0.2)` → `LSTM(64)` → `Dropout(0.2)` → `Dense(24, linear)`; `Adam(lr=1e-4)`, **`loss='mae'`**, `metrics=['mse']`; **`epochs=150`**, `batch_size=16`, `EarlyStopping(patience=15, restore_best_weights=True)` + `ModelCheckpoint('lstm_best_model.keras')`. A perda MAE e o limite de 150 vieram da busca de hiperparâmetros (Etapa 5, out/2026), escolhida **só pela validação**. O processo e as tabelas estão documentados em markdown na Seção 7 do notebook. O script da busca (`ajuste_hiperparametros.py`) e o CSV de resultados foram **removidos de propósito** para manter o repo simples — estão no histórico do Git (commit `27513e2`). Não recriar sem o usuário pedir.
- **Armadilha do Keras 2.10:** `restore_best_weights=True` só restaura os melhores pesos quando o EarlyStopping **dispara**; se o treino bater no limite de epochs, ficam os pesos do último epoch. O notebook restaura manualmente nesse caso — manter isso em qualquer treino novo.
- `SEED = 42` fixado em `np.random` e `tf.random`.

## Estilo dos notebooks

Cada etapa é uma **célula markdown de título/explicação didática** seguida de **uma ou poucas células de código curtas**, com comentários abundantes explicando o "porquê". Ao adicionar funcionalidade, **quebre no mesmo padrão**: markdown de seção + células pequenas por sub-etapa (cálculo, geração das previsões, métricas, gráficos), espelhando as seções numeradas existentes. As seções são numeradas sequencialmente e o **resumo é sempre a última** (hoje Seção 13); insira conteúdo novo antes dele e renumere se necessário.

Gráficos: só `plt.show()` para exibição inline. **Não usar `plt.savefig(...)`** — os autores não querem arquivos de imagem soltos no repo.

Métricas de comparação são sempre impressas lado a lado com os valores do paper de referência.

## Bases de dados

- **`Base Principal - Valladolid/`** — dataset do paper de referência. Dois prédios universitários em Valladolid/Espanha, horário, 2016–2020 (5 anos). `db_building_{A,B}.csv` = cru; `db_building_{A,B}_features.csv` = saída do pré-processamento (energia + clima NASA POWER + feriados + features de calendário). Prédio A ~48–470 kWh; Prédio B ~6–259 kWh (mediana 50 — o consumo baixo do B é real: noites, fins de semana e férias).
- **`Base Nova - Brasileira/`** — dados reais coletados (FCT). `tensão-corrente-Ala_{A,B}-FCT-limpo.txt` e `-Geral-`. Formato **diferente**: `;` como separador, vírgula decimal, data `dd/mm/aaaa`, **intervalo de 5 min**, período 22/01/2025 → 09/06/2025 (~4,5 meses, bem menor que Valladolid). Colunas: `Data;Hora;Dem.Ativa(kW);Dem.Reat.(kVAr);Tensão(kV);Corrente(A);Fat.Pot.;Fat.Carga(%)`. Contém `null` e longos trechos de zeros — precisa de limpeza/resampling próprios antes de usar no LSTM.

## Armadilhas conhecidas

- ~~Filtro `ENERGY < 50`~~ **resolvido (out/2026):** ele apagava metade do Prédio B (22.062 horas). Trocado pelo critério de quedas isoladas, que corrige 2 horas no B e nenhuma no A em 2016–2019 (resultados do A inalterados). O `db_building_A_features.csv` teve só as 6 horas de 04/05/2020 restauradas (eram leituras reais do lockdown); o restante do arquivo é o original do Colab, de propósito — regerar localmente muda o último dígito de `hour_sin` (versão do NumPy) e gera diff em 7 mil linhas sem mudar nada de fato.
- **`HOLIDAY` de 2020 muda de critério na base original:** sem fins de semana (só 6% marcados) e sem férias acadêmicas, só feriados oficiais. O `TCC_DADOS.ipynb` corrige os fins de semana de 2020 (restrito a 2020); as férias não. Ao usar 2020, evitar janeiro e julho–dezembro (a fase 3 do `TCC_ANOMALIAS.ipynb` usa fev–jun).
- Não há `.gitignore`. Artefatos de execução que **não** deveriam ser commitados: `Notebooks/.ipynb_checkpoints/` e `lstm_best_model.keras` (do `ModelCheckpoint`). Os CSVs `*_features.csv` em `Base Principal - Valladolid/` **são** versionados de propósito (são a entrada do notebook de modelagem, já que o pré-processamento roda no Colab).

## Referência

Mariano-Hernández et al. (2021), prédios de Valladolid. Alvos do paper (Prédio 1 / LSTM): R² 0.79, RMSE 32.26 kWh, MAE 17.74 kWh, MAPE 10.18%. Melhor modelo individual do paper: XGBoost (MAPE 8.83%); melhor ensemble: MAPE 7.85%. Resultado atual do repo (Prédio A, após a Etapa 5): **R² 0.8192, RMSE 30.21, MAE 17.26, MAPE 10.14%** — supera o LSTM do paper nas quatro métricas (no MAPE por apenas 0,04 p.p., na prática empate). Antes do ajuste: R² 0.8036, RMSE 31.48, MAE 18.96, MAPE 11.33%. (O Prédio B, num notebook anterior já apagado, dava MAPE ~11.4%, mas sobre a base com metade da série interpolada pelo filtro antigo — número inválido; o `db_building_B_features.csv` foi regerado com o critério novo.)

Repo: `github.com/LucasMonteiroSoares/TCC`.
