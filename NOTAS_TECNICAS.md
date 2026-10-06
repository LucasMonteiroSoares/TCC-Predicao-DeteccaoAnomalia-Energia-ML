# Notas Técnicas — Achados e Decisões

Registro do que foi **descoberto e decidido** ao longo do trabalho, com as evidências que
sustentam cada conclusão. Complementa os outros dois documentos:

- [`CLAUDE.md`](CLAUDE.md) — como trabalhar no repositório (ambiente, convenções)
- [`PLANO_TCC_II.md`](PLANO_TCC_II.md) — o que ainda falta fazer (as 6 etapas)
- **este arquivo** — o que já foi feito e o que aprendemos no caminho

Última atualização: **14/09/2026**.

---

## 1. Etapa 1 — Baseline de mediana histórica ✅

A célula monolítica que calculava o baseline virou a **Seção 12** do
`TCC_LSTM_2019_A.ipynb`, quebrada em 10 células no padrão didático do resto do notebook
(markdown de seção → perfil mediano → previsões → métricas → tabela comparativa → 3 gráficos).
O resumo passou a ser a Seção 13.

**Otimização feita:** o laço duplo original fazia ~209 mil consultas ao perfil, uma a uma. Foi
substituído por um `reindex` vetorizado. A equivalência foi verificada com dados sintéticos —
resultado **idêntico** (erro máximo 0,00) e **158× mais rápido**.

**Decisões:**
- Sem `plt.savefig` — gráficos só inline (preferência dos autores).
- O notebook do Prédio B foi **apagado de propósito**. Manter dois notebooks quase iguais gerava
  divergência. Todo o desenvolvimento acontece no `TCC_LSTM_2019_A.ipynb`; o do Prédio B será
  recriado a partir dele quando estiver pronto.
- Criado `.gitignore` (checkpoints do Jupyter, modelos `.keras`).

---

## 2. A base brasileira (FCT/UFG) — o que ela realmente é

A fonte da medição é outro TCC, em `Documentos/`:

> OLIVEIRA FILHO, Rodrigo Metello de. **Painel de Visualização e Análise de Dados de Consumo de
> Energia Elétrica no Prédio da Faculdade de Ciências e Tecnologia, utilizando o PowerBI.**
> TCC (Engenharia Elétrica) — UFG, 2025. Orientador: Prof. Dr. Fernando Nunes Belchior.

É **referência citável** para descrever a instrumentação — um ponto forte que a maioria dos
datasets improvisados não tem.

### O que cada medidor mede

| Arquivo | O que é |
|---|---|
| `...Geral-FCT-limpo.txt` | Medidor na entrada do **Quadro Geral de Força (QGF-1)** — consumo global da edificação |
| `...Ala_A-FCT-limpo.txt` | **Só o circuito de climatização (ar-condicionado) da Ala A** |
| `...Ala_B-FCT-limpo.txt` | **Só o circuito de climatização da Ala B** |

**As Alas não são metades do prédio** — são subsistemas de ar-condicionado, subconjuntos do
Geral. Modelar uma Ala mudaria a pergunta de pesquisa de "prever consumo predial" para "prever
consumo de ar-condicionado".

### Instrumentação (§4.3 do TCC do Rodrigo)

- Transdutores **CCK 4400**, classe de exatidão 0,5%, amostragem True RMS
- TCs bipartidos, relação 600/5 A
- Memória de massa de 35 dias
- **Intervalo de integração: 15 minutos**
- Local: **Campus Aparecida de Goiânia** (não o Setor Universitário, em Goiânia)

### Escopo da medição

Existe um **ramal do Restaurante Universitário derivado a montante do medidor geral** — logo,
nem o `Geral` cobre todo o complexo faturado. Isso explica a divergência com a concessionária
(julho/2025: medição interna 5.206,76 kWh × fatura 7.833 kWh).

---

## 3. Problemas encontrados nos dados

### 3.1 Arquivos das Alas: descartados ❌

- **`Ala_A` e `Ala_B` são byte a byte idênticos** (mesmo MD5: `16a7ac7a...`). Um dos dois é
  exportação errada.
- **`Ala_A` registra valores maiores que o `Geral` em 89,2% das horas**, com razão mediana de
  **4,2×**. Fisicamente impossível: um circuito terminal não pode consumir mais que o quadro que
  o alimenta.

Sem contato com os professores para esclarecer, os dois arquivos foram **descartados**.
Documentar essa detecção no texto é rigor metodológico, não fraqueza.

### 3.2 Resolução real é 15 min, não 5

O arquivo vem em passos de 5 minutos, mas os valores **só mudam nos minutos `:05`, `:20`, `:35`
e `:50`** — cada leitura de 15 min aparece replicada 3 vezes. Confirma o que o TCC do Rodrigo
documenta.

Para a agregação horária isso é indiferente (média de 12 valores em que cada um dos 4 distintos
aparece 3× = média dos 4). Mas **qualquer modelagem em resolução de 5 min estaria usando dados
triplicados**.

### 3.3 Trechos sem dado

| Trecho | O que é |
|---|---|
| 22/01 → 29/01 | Medidor antes de entrar em operação (tudo zero) |
| **03/02 12h → 06/02 23h** | **Apagão de 84 h seguidas** — longo demais para interpolar |
| 07/02 01h → 08h | Bloco menor de 8 h |
| Fim do arquivo | Linhas com `null` |

**Solução:** recortar a série para começar em **08/02/2025**, logo após o apagão. Custa 8 dias e
entrega uma série **sem nenhuma hora zerada**.

---

## 4. Validação do medidor `Geral` (sem precisar falar com ninguém)

Três verificações independentes confirmam que o `Geral` é confiável:

1. **Coerência física interna.** `P = √3 × V × I × FP` bate com a potência medida em **99,4% das
   linhas** dentro de 10% (erro mediano 4,7%).
2. **Ordem de grandeza.** Nossos meses completos dão ~3.237 kWh/mês e pico de 51,3 kW, contra
   5.206,76 kWh e 36,60 kW publicados para julho. Mesma ordem, sem erro de escala de TC.
3. **O dado reproduz sozinho uma política documentada em outra fonte.** O TCC do Rodrigo descreve
   desligamento automático do ar-condicionado às **17h30 e 18h00**. O perfil de dias letivos cai
   **60% entre 17h e 19h** — de 14,07 kWh (pico das 14h) para 1,38 kWh às 18h. Nenhuma
   coincidência explica isso.

O erro nas Alas é de exportação daqueles arquivos e **não contamina o `Geral`**.

---

## 5. Enriquecimento: clima e calendário

### NASA POWER

A base de Valladolid **também é NASA POWER**, então usamos a mesma fonte para manter as features
comparáveis. Coordenada usada: `-16.6748, -49.2435`.

> Nota: essa coordenada é da Sede Administrativa em Goiânia, e a FCT fica em Aparecida de
> Goiânia. Decidimos **não corrigir** — os prédios são próximos e caem na mesma célula da grade
> de reanálise (~50 km), não justificando o retrabalho.

**São necessárias duas chamadas**, porque `T2M_MAX`, `T2M_MIN`, `HDD18_3`, `CDD0` e `CDD10` são
grandezas diárias por definição e **não existem no endpoint horário** (devolve erro 422):

```
# horário (variam de hora em hora) — note o time-standard=LST para horário local
/api/temporal/hourly/point?parameters=T2M,RH2M,PRECTOTCORR,ALLSKY_SFC_LW_DWN&...&time-standard=LST

# diário (repetidos nas 24h do dia)
/api/temporal/daily/point?parameters=T2M_MAX,T2M_MIN,HDD18_3,CDD0,CDD10&...
```

**Mudanças de nome** em relação a Valladolid: `PRECTOT` → `PRECTOTCORR`, `ALLSKY` →
`ALLSKY_SFC_LW_DWN`. Os graus-dia mantiveram o nome — e **vêm prontos da API**, não precisam ser
derivados de `T2M`.

Sem `time-standard=LST` os timestamps ficariam 3 horas defasados do relógio do medidor.

### Calendário acadêmico (`HOLIDAY`)

Fonte: Resolução CEPEC/UFG nº 1912/2024 (`Base Nova - Brasileira/CalendarioAcademicoUFG.pdf`).

O dicionário de dados de Valladolid define `HOLIDAY` como *"Feriados e fim de semana"* — então
**não é só feriado**. Aqui usamos a mesma definição, estendida para o **recesso pré-semestre**
(as aulas de 2025/1 só começaram em **06/03**).

```
HOLIDAY = fim de semana  OU  feriado/ponto facultativo  OU  recesso pré-semestre
```

Feriados na janela: 18/04 (Paixão de Cristo), 21/04 (Tiradentes), 01/05 (Dia do Trabalho),
11/05 (Aniversário de Aparecida de Goiânia), 24/05 (Padroeira de Goiânia).

> Detalhe útil: os dois feriados **municipais** caíram em fim de semana em 2025, então a dúvida
> sobre qual município se aplica (Goiânia × Aparecida) **não altera o resultado**.

---

## 6. Decisões de modelagem e o porquê de cada uma

| Variável | Decisão | Motivo (medido nos dados) |
|---|---|---|
| `HDD18_3` | **Descartada** | Constante zero — em Goiânia a média diária nunca cai abaixo de 18,3 °C. Além de não informar nada, **quebraria o `MinMaxScaler`** (divisão por zero) |
| `CDD10` | **Descartada** | Colinear perfeita com `CDD0` (r = 1,0000; diferença fixa de exatamente 10) |
| `month_sin`, `month_cos` | **Fora das features** | Só 4 meses de série; os meses do teste nunca aparecem no treino |
| `CORRENTE` | **Fora das features** | r = **+0,9998** com o target — cópia reescalada do consumo |
| `POT_REAT` | **Fora das features** | r = **+0,9744** com o target |
| `Tensão(kV)` | **Descartada** | Praticamente constante em 0,4 kV |

**Target:** `ENERGY` (kWh/h) = média horária de `Dem.Ativa(kW)`. A média da potência na hora
**é** a energia em kWh daquela hora.

**Divisão:** cronológica **70/15/15** (não dá para separar por ano como em Valladolid).

**Métricas:** **MAE e RMSE** como principais, **não MAPE**. Justificativa quantificada: com a
mediana em ~1 kWh/h, um erro fixo de 1 kWh produziria **70% de MAPE nesta base** contra **0,7%
em Valladolid** — o MAPE aqui mede mais a escala do prédio do que a qualidade do modelo.
Reportamos também MAPE restrito às horas de prédio ativo (≥ 2 kWh).

---

## 7. Resultado da modelagem (primeira rodada)

Arquitetura **idêntica** à de Valladolid, de propósito — mudar o modelo junto com a base
impediria saber de onde vem a diferença.

| Métrica | FCT/UFG | Valladolid A |
|---|---|---|
| R² | **−0,0019** | 0,8079 |
| RMSE | 2,77 kWh | 31,14 kWh |
| MAE | 2,20 kWh | 18,40 kWh |
| MAPE (ativo) | 44,6 % | 10,91 % |

**R² ≈ 0 significa que o modelo não supera chutar a média.** O baseline de mediana histórica
ganha do LSTM no MAE (1,83 × 2,20).

### Por que — diagnóstico nos dados

- **Volume**: ~2.000 exemplos de treino contra 26.256 em Valladolid (**7,5%**), para uma rede de
  123 mil parâmetros.
- **Melhor epoch = 3.** A validação parou de melhorar quase imediatamente — a rede decora antes
  de aprender algo generalizável.
- **Desvio de distribuição**: treino com média 4,52 kWh/h contra 2,62 no teste. O pico de
  51 kWh/h **só existe no treino**.
- **Desequilíbrio de `HOLIDAY`**: 54% no treino contra 33% no teste — todo o recesso
  pré-semestre caiu no treino.

### Enquadramento

Isso **é** o capítulo, não um fracasso: o trabalho mostra, com dados reais e metodologia
controlada, que a mesma arquitetura que atinge R² 0,81 com 5 anos de histórico não generaliza
com 4 meses. É resposta concreta à pergunta "quanto de histórico é necessário".

### Caminhos em ordem de retorno esperado

1. **Arquitetura menor** — 1 camada LSTM com 32–64 unidades
2. **Transfer learning Valladolid → FCT** — ataca a causa raiz
3. **Modelos mais simples** (MLR, RF, XGBoost) — costumam ganhar de redes neurais em bases
   pequenas; se algum superar o LSTM, é conclusão relevante por si só
4. **Treinar só no período letivo** (a partir de 06/03) — elimina o desequilíbrio de `HOLIDAY`

---

## 8. Arquivos produzidos

### Notebooks (`Notebooks/`)

| Arquivo | O que faz |
|---|---|
| `TCC_DADOS_BR.ipynb` | Tratamento da base FCT: recorte, kW→kWh, NASA POWER, `HOLIDAY`, features, diagnóstico. Gera `db_fct_geral_features.csv` |
| `TCC_LSTM_BR.ipynb` | LSTM sobre a base FCT, mesma arquitetura de Valladolid, com baseline de mediana |

Ambos foram **executados de ponta a ponta** para validação. Estão salvos sem saídas.

### Dados (`Base Nova - Brasileira/`)

| Arquivo | Conteúdo |
|---|---|
| `clima_nasa_fct.csv` | 3.336 linhas horárias, 9 variáveis climáticas (22/01 → 09/06) |
| `calendario_holiday_fct.csv` | 3.336 linhas horárias: `DATE`, `HOLIDAY`, `descricao_feriado` |
| `tensão-corrente-Geral-FCT-enriquecido.csv` | Cópia do arquivo original com clima e `HOLIDAY` anexados. As 8 colunas originais são **byte a byte idênticas** ao original |
| `db_fct_geral_features.csv` | **Saída do `TCC_DADOS_BR.ipynb`** — 2.918 linhas horárias × 24 colunas, pronto para o modelo |

> Atenção ao ler o arquivo `-enriquecido.csv`: as colunas originais usam **vírgula decimal** e as
> novas usam **ponto**. Isso foi mantido de propósito para não alterar os dados que os autores da
> medição já trataram.

---

## 9. Armadilhas técnicas que custaram tempo (para não repetir)

- **`pd.read_csv` converte o texto `null` em `NaN` silenciosamente.** Ao copiar um arquivo
  preservando-o intacto, use `keep_default_na=False`, senão os `null` viram campos vazios.
- **Atribuir uma `Series` com índice diferente ao DataFrame produz colunas inteiras de `NaN`.**
  O pandas alinha pelo índice. Ao construir um DataFrame com índice de datas a partir de um
  DataFrame com índice numérico, converta com `.to_numpy()`.
- **Nomes de arquivo com acento quebram em `bash -c` no Windows.** Use `glob.glob('*padrão*')`
  dentro de um script `.py` em vez de digitar o nome direto na linha de comando.
- **Saída linear do LSTM prevê energia negativa.** Nesta base 8,2% das previsões saíram
  negativas (mínimo −3,99 kWh). Truncar em zero como pós-processamento.
- Os notebooks da pasta rodam com caminho relativo a `Notebooks/` — os dados estão em
  `../Base Principal - Valladolid/` e `../Base Nova - Brasileira/`.

---

## 10. Detecção de anomalias — Flags A, B, C e combinação (`TCC_ANOMALIAS.ipynb`)

### Desenho

- **Três fases:** calibrar no 2019 original → validar numa cópia de 2019 com anomalias inseridas
  → aplicar em **2020**, que o modelo nunca viu e contém o **lockdown da COVID** (estado de alarme
  em 14/03/2020; a partir de 16/03 os dias úteis caem ao nível de fim de semana, e abril fica 46%
  abaixo de 2019). É uma anomalia real com data conhecida.
- **Base simulada:** 48 eventos = 4 tipos (degrau noturno, queda no expediente, deriva de
  24–48 h, pico de 1 h) × 3 intensidades (20/40/80%) × 4 repetições, no máximo um por semana,
  semente 42. Arquivo `anomalias_simuladas_2019.csv`, com colunas de gabarito.
- **O LSTM é rodado de novo sobre a série simulada** (`exportar_previsoes_lstm.py --energia ...`).
  Reaproveitar as previsões da série limpa seria errado: o modelo usa as 25 h anteriores como
  entrada e passa a "acompanhar" uma anomalia longa, encolhendo o resíduo.
- **Resíduo = real − previsão feita à meia-noite** para o dia inteiro (1 janela por dia).
- **Flag A:** z-score robusto (mediana e 1,4826·MAD) **calibrado por hora do dia** — o erro
  normal vai de σ ≈ 7 kWh de madrugada a ≈ 24 kWh no fim da tarde —, limiar |z| > 3,5
  (Iglewicz e Hoaglin, 1993), persistência de 3 em 4 h.

### Resultado (com o LSTM ajustado da Seção 11)

| Medida | LSTM original (MSE) | **LSTM ajustado (MAE)** |
|---|---|---|
| Detectados — 80% / 40% / 20% | 12/12 · 11/12 · 2/12 | **12/12 · 12/12 · 4/12** |
| Detecção geral | 69% | **78%** |
| Picos isolados ignorados | 12/12 | 12/12 |
| Atraso mediano — degrau, queda / deriva | 2 h / 14 h | 2 h / 18 h |
| Alarmes falsos (2019 original) | 4,1 por mês | 4,7 por mês |

O notebook está salvo com a execução do LSTM ajustado; a comparação entre os dois está na
Seção 10 dele.

### O que aprendemos

- **O piso de detecção (~40%) é imposto pelo erro do LSTM**, não pelo método: 20% fica entre 2 e
  3,5 σ conforme a hora. **Comprovado:** com o preditor ajustado, σ médio caiu de 18,1 para
  14,8 kWh e a detecção geral subiu de 69% para 78% — liga a Etapa 5 à Etapa 4.
- **Os "alarmes falsos" são erros do próprio LSTM nas transições de calendário:** 37 dos 56 caem
  em feriados/férias em dia útil ou no primeiro dia de trabalho depois (89 dos 363 dias); 9 em 11
  dias de volta ao trabalho disparam. Fora disso, ~1,6 por mês. A troca da perda não resolveu
  isso — por isso os falsos subiram um pouco.
- **Efeito rebote:** 15 alarmes aparecem até 48 h depois de uma anomalia inserida, porque o LSTM
  a carrega na janela de entrada para a previsão do dia seguinte.
- **Limiar fixado em 3,5 de antemão.** Em 3,0 a detecção sobe de 78% para 86% com +1,3 alarme
  falso/mês, mas escolher o limiar pela mesma tabela de avaliação seria otimismo.

### Flags B e C e a combinação (out/2026)

- **Flag B — SARIMAX(1,0,1)(1,1,1)₂₄** com o calendário como **24 indicadores de feriado (um por
  hora)**, ajustado em out–dez/2018 (~4 min) e aplicado a 2019 com parâmetros fixos, previsão de
  véspera. A forma do calendário foi escolhida **só com 2018** (ajuste ago–out, avaliação nov–dez):
  `HOLIDAY` simples 25,5 kWh de MAE contra 11,5 com `HOLIDAY` por hora. Em 2019: MAE 22,0 (LSTM
  18,0); correlação entre os resíduos dos dois = 0,42. Mesmo detector da Flag A (z robusto por
  hora, 3,5, persistência 3/4).
- **Flag C — cercas de Tukey (Q1 − 1,5·IQR, Q3 + 1,5·IQR)** sobre o consumo bruto, por hora × tipo
  de dia (seg–sex normais + uma categoria para `HOLIDAY = 1`), histórico 2016–2018. Sem modelo.
- **Combinação:** alarme quando ≥ 2 das 3 flags estão ativas na mesma hora.

| | A (LSTM) | B (SARIMA) | C (IQR) | Combinação |
|---|---|---|---|---|
| Detectados 20 / 40 / 80% | 4 · 12 · 12 | 4 · 8 · 12 | 4 · 6 · 11 | 3 · 8 · 12 |
| Detecção geral | **78%** | 67% | 58% | 64% |
| Falsos/mês | 4,7 | 3,2 | 5,4 | **2,5** |

- **As flags erram em lugares diferentes** (coincidem em 17–41% das horas de alarme): A nas voltas
  ao trabalho (9 de 11), B nos fins de semana (12 vs 4 da A), C em feriados/férias (54 de 64).
- **Combinação = metade dos falsos, menos sensibilidade.** A sozinha para triagem;
  combinação para alarme a uma pessoa.
- Feriados/férias seguem como a maior fonte de falsos em todos (20 dos 30 da combinação) — a
  categoria `HOLIDAY = 1` mistura regimes de consumo muito diferentes.
- **Regra de detecção corrigida:** só conta o alarme **novo** (ativo na simulada e não na original,
  na mesma hora). Antes, um alarme pré-existente que coincidisse com a janela da anomalia contava
  como detecção — isso inflava a C (64% → 58%) e a combinação (67% → 64%); A e B não mudaram.
- O pico "detectado" pela B (1) e pela combinação (1): o pico completou uma janela em que duas horas
  vizinhas já estavam acima do limiar (sozinho, não dispara pela persistência 3/4).
- **Precisão retirada da apresentação (decisão dos autores, out/2026).** Era episódios que encostam
  numa anomalia inserida ÷ total de episódios na série simulada. Saiu porque depende de quantas
  anomalias inserimos (mais anomalias → precisão maior sem mudar o detector) e porque metade dos
  alarmes "falsos" já existia no consumo real de 2019, sem rótulo para saber se eram problemas
  reais. Métricas apresentadas: **detecção geral** e **alarmes falsos por mês**. Para referência:
  exigir as 3 flags daria ~63% de precisão e 0,9 falso/mês, mas só 53% de detecção (6/12 a 40%).
### Fase 3 — estudo de caso: o lockdown de 2020 (sem nenhum ajuste nos detectores)

**Enquadramento combinado com os autores:** é um **estudo de caso**, não uma avaliação — um evento
real, extremo e único, que ilustra o comportamento dos detectores e testa a calibração fora da
amostra, mas não permite calcular taxas. O notebook tem, no fim da Seção 13, um balanço com
vantagens, limitações e próximos passos (usar no texto do TCC).

Limiares calibrados em 2019, cercas de 2016–2018, modelos treinados até 2018. Análise restrita a
**fev–jun/2020** (a base não marca as férias de 2020 — ver Seção 12). LSTM em 2020: R² 0,82.

| | A | B | C | Combinação |
|---|---|---|---|---|
| Alarmes nas 6 semanas antes (01/02–13/03) | 0 | 0 | 0 | 0 |
| 1º alarme (estado de alarme: 14/03; 1º dia útil 16/03) | **16/03 14h** | 17/03 10h | 23/03 2h | 01/04 1h |
| Dias úteis do lockdown com alarme (de 70) | 20 | 4 | **49** | 15 |

- **Modelos detectam a mudança e depois se acostumam** (usam o consumo recente como entrada): o
  SARIMA quase por completo; o LSTM em parte — segue ~30 kWh acima na média diária porque o
  calendário diz "dia útil", e a A alarma de forma intermitente.
- **A C demora (consumo caiu aos poucos dentro das cercas largas) mas não se acostuma**: 111 e
  158 h de alarme em abril e maio, contra média de 37 h/mês em 2019.
- **A votação ≥ 2 chegou 2 semanas atrasada** — a flag mais rápida e a mais persistente raramente
  coincidem. Proposta (trabalho futuro): alarme de mudança (A/B) confirmado por alarme de estado (C).

- Curiosidade de dado: há 1 hora de fim de semana com `HOLIDAY = 0` em 2016 (02/10), o que cria uma
  145ª combinação na Flag C. Não aparece em 2019, sem efeito.

---

## 11. Ajuste de hiperparâmetros do Prédio A (Etapa 5)

**Protocolo:** script `ajuste_hiperparametros.py` (rodava no `tcc_env`, sem acompanhamento,
retomável), gravando uma linha por treino em `ajuste_hiperparametros.csv`. **Os dois foram
removidos do repo** depois de definida a configuração, para simplificar; estão no histórico do
Git (commit `27513e2`). O processo completo, com as tabelas, está na Seção 7 do notebook.
Escolha **só pelo MAPE da validação** (12/09 a 31/12/2018, mesmas horas em todas as
configurações), 2 execuções por configuração. 2019 avaliado uma única vez, no notebook.

**Por que o MAPE perdia antes:** metade dele vinha de fins de semana, feriados e férias (6,0 dos
11,3 p.p.), e a perda MSE favorece os picos (onde já ganhávamos em RMSE).

| Configuração (validação) | MAPE | MAE |
|---|---|---|
| **Perda MAE, janela 25 h** ← vencedora | **7,24%** | **12,75** |
| Perda MAE, janela 48 h | 7,89% | 13,60 |
| Perda MSE, janela 48 h | 8,73% | 14,69 |
| Perda MSE, janela 25 h (original) | 8,94% | 15,28 |
| Batch 64 (lr 1e-3 ou 3e-4) | 13,9–15,0% | — |

**Teste 2019 (uma vez):** R² 0,8192 · RMSE 30,21 · MAE 17,26 · MAPE 10,14% (antes: 0,8036 ·
31,48 · 18,96 · 11,33%). Supera o LSTM do paper (0,79 · 32,26 · 17,74 · 10,18%) nas quatro; no
MAPE a margem é de 0,04 p.p. — dizer "empata no MAPE e supera nas demais" é o honesto.

### O que aprendemos

- **A função de perda foi a alavanca principal**, não a arquitetura nem a janela.
- **Batch 64 é ruim nesta base** com qualquer lr testado: a validação piora a partir do epoch 5–8.
- **Janela de 48 h não ajudou** com a perda MAE. A de 168 h não foi testada (2–4 h por treino em
  CPU; a RTX 5070 da máquina não roda no TF 2.10 do Windows, que só suporta CUDA 11).
- **Armadilha do Keras 2.10:** `restore_best_weights` só restaura quando o EarlyStopping dispara.
  Treinos que batem no limite de epochs ficam com os pesos do último epoch. Descoberto no meio da
  busca; as execuções afetadas estão marcadas `pesos_do_melhor_epoch = False` no CSV e ficaram
  fora da comparação. Agora o notebook restaura manualmente.
- **No Prédio A, mesma semente → mesmo resultado** (a variação vem da semente, não de
  não-determinismo). Diferente da base brasileira.
- Backup do modelo antigo (MSE) foi guardado fora do repo antes de sobrescrever o
  `lstm_best_model.keras`.

### Ensemble (`TCC_COMPARACAO_MODELOS.ipynb`, Seção 13)

- **Composição fixada antes de ver o resultado:** LSTM + RF + XGBoost, média simples. Justificativa:
  são os três mais bem colocados do paper entre os modelos que temos (MLR é o último). Escolher a
  combinação ou ajustar pesos olhando 2019 seria otimizar sobre o teste.
- **Resultado:** MAPE 8,88% · MAE 15,19 · RMSE 27,07 · R² 0,85 — melhor de todos os nossos, empate
  prático com o XGBoost do paper (8,83 · 15,00 · 27,23 · 0,85). O ensemble do paper (7,85%) segue
  ~1 p.p. à frente, mas combina cinco modelos, incluindo arquiteturas que não treinamos.
- **O LSTM quase não contribui:** RF + XGBoost sozinhos dão 8,85%; com o LSTM, 8,88% (MAE melhora
  0,06). Os erros dos três são muito correlacionados (0,76–0,83), sobra pouco para a média cancelar.
- Com a perda MAE, a razão RMSE/MAE do LSTM subiu de 1,66 para 1,75 (igual ao XGBoost). O antigo
  "indício de erros mais homogêneos no LSTM" do resumo da comparação foi retirado do texto.

---

## 12. Filtro de erro de medição e a base do Prédio B (`TCC_DADOS.ipynb`)

**O problema.** O `TCC_DADOS.ipynb` tratava `ENERGY < 50` como erro de medição e interpolava por
cima. No Prédio A isso não remove nada no período de modelagem. No **Prédio B removia 22.062
horas — metade da série** —, porque 50 kWh é a mediana do consumo desse prédio. O
`db_building_B_features.csv` antigo era, portanto, metade interpolação.

**Evidência de que os valores baixos do B são reais:** 74–76% das horas de 0h a 4h e dos fins de
semana ficam abaixo de 50 kWh (prédio vazio); os mínimos (5,6 kWh) caem nas férias de agosto e em
feriados; não há zeros nem negativos; a maior sequência de valores idênticos é de 2 horas (nada
de medidor travado).

**Critério novo, para os dois prédios: remover só quedas isoladas** — hora abaixo de metade das
duas vizinhas **e** de metade da mediana das 25 h ao redor (um prédio não desliga e religa em uma
hora). Resultado: **2 horas no B** (08/03/2019 08h e 18/05/2020 20h) e **0 no A**.

**Impacto no Prédio A: nenhum em 2016–2019** (verificado: valores idênticos). As 6 horas de
04/05/2020 que o filtro antigo apagava eram leituras reais do lockdown e foram restauradas —
relevante para a fase 3 da detecção de anomalias. O arquivo do A **não** foi regerado inteiro de
propósito: regerar localmente muda o último dígito de `hour_sin` (NumPy diferente do Colab) e
produz diff em 7 mil linhas sem mudança real; só essas 6 linhas foram trocadas.

**Outro problema corrigido no mesmo notebook:** a troca de prédio era feita por linhas comentadas
separadas, e a última execução salva tinha **lido o B e exportado com o nome do A**. Quem rodasse
o notebook como estava sobrescreveria a base do A com dados do B. Agora uma variável `PREDIO` no
topo controla leitura e exportação.

**`HOLIDAY` de 2020 muda de critério na base original (achado na fase 3):** em 2016–2019, 100% dos
fins de semana têm `HOLIDAY = 1` e as férias acadêmicas são marcadas (jul/ago com ~22 dias úteis
cada, recesso de Natal, Páscoa); em 2020, só 6% dos fins de semana e **nenhuma** férias — só os
feriados oficiais. Nos dois prédios, já no arquivo cru. Corrigido no `TCC_DADOS.ipynb` só o
inequívoco: **fins de semana de 2020 = 1** (restrito a 2020, nada de 2016–2019 muda; no A, só a
coluna `HOLIDAY` dessas 2.352 linhas foi trocada). Férias de 2020 **não** reconstruídas (sem o
calendário) → quem usar 2020 deve evitar jan e jul–dez. Com a correção, o R² do LSTM em 2020 subiu
de 0,78 para 0,82.

**Consequência:** o MAPE de 11,44% do Prédio B (notebook antigo, apagado) é inválido. A Tabela 2 do
paper confirma: o LSTM deles tem MAPE de **19,36%** no Building 2 — só possível com os valores
baixos mantidos na série.

### Resultado no Prédio B (`TCC_LSTM_2019_B.ipynb`, recriado em out/2026)

Mesma configuração do A, **sem busca própria** (para testar se ela generaliza):

| | Nosso — B | Paper — B | Nosso — A | Paper — A |
|---|---|---|---|---|
| R² | **0,830** | 0,83 | 0,819 | 0,79 |
| RMSE | 16,52 | 16,38 | 30,21 | 32,26 |
| MAE | 10,05 | 9,33 | 17,26 | 17,74 |
| MAPE | 21,77% | 19,36% | 10,14% | 10,18% |

- **R² empata com o paper nos dois prédios** — a configuração generaliza em capacidade explicativa.
- **Nas métricas de erro o B fica um pouco atrás** (MAE +0,72 kWh, MAPE +2,4 p.p.): o ajuste foi
  feito olhando só o A. Busca própria no B = trabalho futuro.
- MAPE e erros em kWh **não se comparam entre prédios** (B consome ~40% do A); usar R².
- Baseline de mediana no B: R² 0,21 (no A, 0,55).
- Referências do paper para o Building 2: melhor individual CNN 16,96%; melhor ensemble (C4)
  15,14%. A comparação A × B está na Seção 14 do `TCC_COMPARACAO_MODELOS.ipynb`.
- O B salva o modelo em `lstm_best_model_B.keras` para não sobrescrever o do A.

---

## 13. Pendências

- [ ] Confirmar com a fonte qual arquivo de Ala é o correto (os dois são idênticos) e por que a
      Ala registra mais que o Quadro Geral. **Sem contato com os professores no momento** — as
      Alas seguem descartadas.
- [ ] Rodar os notebooks BR e decidir o enquadramento final do capítulo.
- [ ] Testar arquitetura reduzida e transfer learning.
