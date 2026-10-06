# -*- coding: utf-8 -*-
"""Roda no tcc_env (precisa do TensorFlow) e exporta as previsoes do LSTM ja treinado
para CSV, para serem usadas nos notebooks que rodam no tcc_ml_env (sem TensorFlow):
TCC_COMPARACAO_MODELOS.ipynb e TCC_ANOMALIAS.ipynb.

Nao altera nada do TCC_LSTM_2019_A.ipynb - reconstroi o mesmo pipeline aqui, a partir
dos mesmos dados e do modelo ja salvo (lstm_best_model.keras), para nao exigir reexecucao
do treino.

Uso:
    python exportar_previsoes_lstm.py
        Previsoes sobre o teste original (2019) -> lstm_previsoes_teste.csv

    python exportar_previsoes_lstm.py --energia ARQUIVO.csv --saida SAIDA.csv
        Substitui a coluna ENERGY de 2019 pela do ARQUIVO (colunas DATE e ENERGY) antes de
        prever. Usado pelo TCC_ANOMALIAS.ipynb para prever sobre a serie com anomalias
        inseridas: o modelo precisa ver a anomalia no historico de entrada, como veria na
        pratica. O scaler continua ajustado no treino original (2016-2018).

    python exportar_previsoes_lstm.py --ano 2020 --saida SAIDA.csv
        Preve outro ano que o modelo nunca viu (usado na fase 3 do TCC_ANOMALIAS.ipynb, que
        procura o lockdown da COVID em 2020). O modelo e o scaler continuam os mesmos.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf

BASE = '../Base Principal - Valladolid'

parser = argparse.ArgumentParser()
parser.add_argument('--energia', help='CSV com DATE e ENERGY para substituir a energia do ano previsto')
parser.add_argument('--ano', type=int, default=2019, help='ano a prever (padrao: 2019, o teste)')
parser.add_argument('--saida', default=f'{BASE}/lstm_previsoes_teste.csv')
args = parser.parse_args()

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

df = pd.read_csv(f'{BASE}/db_building_A_features.csv',
                 parse_dates=['DATE'], index_col='DATE')

train_df = df[df.index.year <= 2018].copy()
test_df = df[df.index.year == args.ano].copy()

if args.energia:
    nova = pd.read_csv(args.energia, parse_dates=['DATE'], index_col='DATE')['ENERGY']
    assert nova.index.equals(test_df.index), 'a serie substituta precisa cobrir o ano previsto hora a hora'
    alteradas = int((nova.values != test_df['ENERGY'].values).sum())
    test_df['ENERGY'] = nova.values
    print(f'ENERGY de {args.ano} substituida por {args.energia} ({alteradas:,} horas alteradas)')

FEATURE_COLS = ['T2M', 'T2M_MAX', 'ALLSKY', 'hour_sin', 'hour_cos',
                'day_of_week_sin', 'day_of_week_cos', 'month_sin', 'month_cos',
                'is_weekend', 'HOLIDAY', 'ENERGY']
FEATURE_COLS = ['ENERGY'] + [c for c in FEATURE_COLS if c != 'ENERGY']
TARGET_IDX = 0

scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(train_df[FEATURE_COLS].values)
test_scaled = scaler.transform(test_df[FEATURE_COLS].values)

N_LAGS, N_AHEAD = 25, 24


def create_sequences(data, n_lags, n_ahead, target_idx=0):
    X, y = [], []
    for i in range(n_lags, len(data) - n_ahead + 1):
        X.append(data[i - n_lags:i, :])
        y.append(data[i:i + n_ahead, target_idx])
    return np.array(X), np.array(y)


X_test, y_test = create_sequences(test_scaled, N_LAGS, N_AHEAD, TARGET_IDX)


def inverse_transform_target(scaled_values, scaler, target_idx, n_features):
    result = np.zeros_like(scaled_values)
    for i in range(scaled_values.shape[0]):
        temp = np.zeros((scaled_values.shape[1], n_features))
        temp[:, target_idx] = scaled_values[i, :]
        result[i, :] = scaler.inverse_transform(temp)[:, target_idx]
    return result


modelo = tf.keras.models.load_model('lstm_best_model.keras')
print(f'Modelo carregado: {modelo.count_params():,} parametros')

y_pred_scaled = modelo.predict(X_test, verbose=0)
n_feat = len(FEATURE_COLS)
y_pred_kwh = inverse_transform_target(y_pred_scaled, scaler, TARGET_IDX, n_feat)
y_test_kwh = inverse_transform_target(y_test, scaler, TARGET_IDX, n_feat)

# Exporta em formato longo: uma linha por (janela, hora do horizonte)
# para permitir tanto as metricas agregadas quanto o MAE por hora do horizonte.
n_janelas, n_horizonte = y_test_kwh.shape
saida = pd.DataFrame({
    'janela': np.repeat(np.arange(n_janelas), n_horizonte),
    'horizonte_h': np.tile(np.arange(1, n_horizonte + 1), n_janelas),
    'y_true_kwh': y_test_kwh.ravel(),
    'y_pred_lstm_kwh': y_pred_kwh.ravel(),
})

saida.to_csv(args.saida, index=False)

# Confere contra as metricas ja registradas no notebook, para garantir que a
# exportacao reproduz o mesmo resultado (nao um pipeline diferente por engano)
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
yt, yp = saida['y_true_kwh'].values, saida['y_pred_lstm_kwh'].values
r2 = r2_score(yt, yp)
rmse = np.sqrt(mean_squared_error(yt, yp))
mae = mean_absolute_error(yt, yp)
m = yt != 0
mape = np.mean(np.abs((yt[m] - yp[m]) / yt[m])) * 100

print()
print(f'Exportado: {len(saida):,} linhas ({n_janelas:,} janelas x {n_horizonte} horas) -> {args.saida}')
print(f'R2 {r2:.4f} | RMSE {rmse:.2f} | MAE {mae:.2f} | MAPE {mape:.2f}%')
if args.energia or args.ano != 2019:
    print('(serie alterada ou outro ano: metricas nao sao comparaveis com o TCC_LSTM_2019_A.ipynb)')
else:
    print('Comparar com o output mais recente do TCC_LSTM_2019_A.ipynb (Secao 10).')
