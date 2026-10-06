# TCC — Predição de Consumo de Energia Elétrica em Ambientes de Smart Campus Utilizando Redes Neurais LSTM

Previsão do consumo de energia das próximas 24 horas com redes LSTM, aplicada a prédios
universitários de Valladolid (Espanha) e da FCT/UFG (Brasil), com comparação contra outros
modelos e, na próxima etapa, detecção de anomalias.

---

## Ordem de leitura dos notebooks

| # | Notebook | O que faz | Ambiente |
|---|---|---|---|
| 1 | `TCC_DADOS.ipynb` | Tratamento da base de Valladolid (prédio escolhido pela variável `PREDIO`) | `tcc_env` |
| 2 | `TCC_LSTM_2019_A.ipynb` | **Modelo principal**: LSTM no Prédio A de Valladolid, com o ajuste de hiperparâmetros | `tcc_env` |
| 3 | `TCC_LSTM_2019_B.ipynb` | O mesmo LSTM, com a mesma configuração, no Prédio B | `tcc_env` |
| 4 | `TCC_COMPARACAO_MODELOS.ipynb` | LSTM comparado com MLR, Random Forest, XGBoost e ensemble; comparação entre os prédios | `tcc_ml_env` |
| 5 | `TCC_ANOMALIAS.ipynb` | Detecção de anomalias com três flags, validada com anomalias simuladas e aplicada ao lockdown de 2020 | `tcc_ml_env` |
| 6 | `TCC_DADOS_BR.ipynb` | Tratamento da base brasileira (FCT/UFG) | `tcc_env` |
| 7 | `TCC_LSTM_BR.ipynb` | O mesmo LSTM aplicado à base brasileira | `tcc_env` |

---

## Pastas e arquivos

### `Notebooks/`

- **`TCC_DADOS.ipynb`** — limpa a base de Valladolid (duplicatas do horário de verão, lacunas,
  valores ausentes) e cria as variáveis de calendário. Gera os `*_features.csv`.
- **`TCC_LSTM_2019_A.ipynb`** — treina o LSTM com 2016–2018 e testa em 2019. Inclui o baseline
  de mediana histórica e a descrição do ajuste de hiperparâmetros.
- **`TCC_LSTM_2019_B.ipynb`** — cópia do notebook do A aplicada ao Prédio B, com os mesmos
  hiperparâmetros (sem ajuste próprio).
- **`TCC_COMPARACAO_MODELOS.ipynb`** — treina MLR, Random Forest e XGBoost com os hiperparâmetros
  exatos do paper de referência, compara com o LSTM, combina os melhores num ensemble e compara
  os resultados dos dois prédios.
- **`TCC_ANOMALIAS.ipynb`** — detecta consumo anormal a partir do erro de previsão do LSTM. Para
  medir se o detector funciona, insere anomalias artificiais (com gabarito) numa cópia de 2019.
- **`TCC_DADOS_BR.ipynb`** — trata a base da FCT: converte potência (kW) em energia horária (kWh),
  busca o clima no NASA POWER e monta a variável de feriados a partir do calendário acadêmico.
- **`TCC_LSTM_BR.ipynb`** — aplica a mesma arquitetura LSTM à base brasileira e discute por que
  o resultado é inferior (pouco volume de dados).
- **`exportar_previsoes_lstm.py`** — script auxiliar: exporta as previsões do LSTM para CSV, para
  que os notebooks de comparação e de anomalias possam usá-las sem precisar do TensorFlow.

### `Base Principal - Valladolid/`

Base do paper de referência: dois prédios universitários, dados horários de 2016 a 2020.

- `db_building_A.csv`, `db_building_B.csv` — dados originais (consumo, clima e feriados)
- `db_building_A_features.csv`, `db_building_B_features.csv` — dados tratados, com as variáveis
  de calendário. **São a entrada dos notebooks de modelagem.**
- `lstm_previsoes_teste.csv` — previsões do LSTM no ano de teste, geradas pelo script acima
- `anomalias_simuladas_2019.csv` — cópia do consumo de 2019 com 48 anomalias inseridas e o
  gabarito de cada uma (gerada pelo `TCC_ANOMALIAS.ipynb`)
- `lstm_previsoes_anomalias.csv` — previsões do LSTM sobre essa série simulada
- `lstm_previsoes_2020.csv` — previsões do LSTM para 2020, ano em que se procura o lockdown

### `Base Nova - Brasileira/`

Medições do prédio da FCT/UFG (Campus Aparecida de Goiânia), jan–jun/2025.

- `tensão-corrente-Geral-FCT-limpo.txt` — **medidor usado no trabalho**: entrada do Quadro Geral,
  consumo global do prédio, a cada 5 minutos
- `tensão-corrente-Ala_A-FCT-limpo.txt`, `tensão-corrente-Ala_B-FCT-limpo.txt` — medidores dos
  circuitos de ar-condicionado. **Não utilizados**: os dois arquivos são idênticos entre si e
  registram valores maiores que o Quadro Geral, o que é fisicamente inconsistente
- `clima_nasa_fct.csv` — variáveis climáticas horárias obtidas da API do NASA POWER
- `calendario_holiday_fct.csv` — variável `HOLIDAY` hora a hora (feriados, fins de semana e
  recesso acadêmico)
- `tensão-corrente-Geral-FCT-enriquecido.csv` — cópia do medidor Geral com clima e `HOLIDAY`
  anexados
- `db_fct_geral_features.csv` — base final tratada, **entrada do `TCC_LSTM_BR.ipynb`**
- `CalendarioAcademicoUFG.pdf` — calendário acadêmico 2025 usado para montar os feriados
- `CordenadasParaNasaPower.txt` — coordenadas usadas na consulta ao NASA POWER

### `Documentos/`

- `AData-DrivenForecastingStrategy...SmartBuildings.pdf` — **paper de referência**
  (Mariano-Hernández et al., 2021)
- `Artigo_TCCI_...pdf`, `Poster_TCCI_...pdf` — entregas do TCC I
- `TCCG - Engenharia Elétrica - Rodrigo Metello...pdf` — TCC que descreve a instalação dos
  medidores da FCT (fonte da base brasileira)

### Arquivos na raiz

- `PLANO_TCC_II.md` — roteiro das etapas do TCC II
- `NOTAS_TECNICAS.md` — registro das decisões tomadas e dos problemas encontrados nos dados
- `CLAUDE.md` — instruções para o assistente de IA (Claude Code) usado no desenvolvimento
- `LICENSE` — licença MIT

---

## Como executar

São necessários dois ambientes Python, porque o TensorFlow 2.10 (usado no LSTM) é incompatível
com as versões atuais do scipy (usadas pelos modelos de comparação):

- **`tcc_env`** — TensorFlow 2.10, para os notebooks de dados e de LSTM
- **`tcc_ml_env`** — scikit-learn, XGBoost e statsmodels atuais, para os notebooks de comparação
  e de anomalias

Antes de rodar o `TCC_COMPARACAO_MODELOS.ipynb`, é preciso executar no `tcc_env`:

```bash
cd Notebooks
python exportar_previsoes_lstm.py
```

O `TCC_ANOMALIAS.ipynb` precisa também das previsões sobre a série simulada. O passo a passo
está no início do próprio notebook.
