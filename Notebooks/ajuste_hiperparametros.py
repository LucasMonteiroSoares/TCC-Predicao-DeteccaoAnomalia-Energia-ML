# -*- coding: utf-8 -*-
"""Busca de hiperparametros do LSTM do Predio A (Etapa 5). Roda no tcc_env.

Reconstroi o mesmo pipeline do TCC_LSTM_2019_A.ipynb e treina uma lista de configuracoes,
gravando o resultado de cada treino numa linha de CSV assim que ele termina. Se o script for
interrompido, basta rodar de novo: as configuracoes ja registradas sao puladas.

REGRA DE OURO: a escolha e feita SO pela validacao (ultimos 10% do treino, fim de 2018).
Este script nao calcula nada sobre 2019. O teste e usado uma unica vez, no notebook, com a
configuracao vencedora - escolher olhando o teste deixaria o resultado otimista e a
comparacao com o paper deixaria de valer.

Nao salva modelos (nao sobrescreve o lstm_best_model.keras do notebook).

Uso:
    python ajuste_hiperparametros.py            # roda todas as configuracoes pendentes
    python ajuste_hiperparametros.py --teste    # 1 epoch da primeira config, so para medir tempo
"""
import argparse
import os
import time

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

BASE = '../Base Principal - Valladolid'
SAIDA = f'{BASE}/ajuste_hiperparametros.csv'

# ── Configuracoes ────────────────────────────────────────────────────────────
# 'atual' reproduz exatamente o notebook e serve de referencia.
PADRAO = dict(n_lags=25, unidades=(128, 64), dropout=0.2, lr=1e-4, batch=16, perda='mse')

# Rodada 1 — batch e learning rate. Define a "base" sobre a qual a rodada 2 e testada.
# Resultado parcial: batch 64 com lr 1e-3 ficou muito pior que a referencia (overfitting ja
# no epoch 8), e a referencia ainda melhorava no epoch 92 de 100 (lr 1e-4 lento demais).
# Por isso os valores intermediarios.
RODADA_1 = [
    dict(nome='atual', **PADRAO),
    dict(nome='rapido_b64_lr1e-3', **{**PADRAO, 'batch': 64, 'lr': 1e-3}),
    dict(nome='b16_lr2e-4',        **{**PADRAO, 'batch': 16, 'lr': 2e-4}),
    dict(nome='b32_lr3e-4',        **{**PADRAO, 'batch': 32, 'lr': 3e-4}),
    dict(nome='b64_lr3e-4',        **{**PADRAO, 'batch': 64, 'lr': 3e-4}),
]

# Rodada 2 — janela (N_LAGS), funcao de perda e limite de epochs, sobre a base vencedora da
# rodada 1. Resultado da rodada 1 (MAPE de validacao, media de 2 execucoes): a configuracao
# 'atual' (batch 16, lr 1e-4) venceu com 9,24% +- 0,05; batch 64 foi ruim com qualquer lr.
# A janela de 168 h ficou de fora: com batch 16, em CPU, levaria de 2 a 4 h por treino.
#
# Correcao no meio da rodada: descobrimos a armadilha do restore_best_weights (ver rodar()).
# As linhas do CSV com pesos_do_melhor_epoch = False foram avaliadas com os pesos do ultimo
# epoch e nao entram na comparacao final. A partir daqui, todas as configuracoes usam limite
# de 150 epochs e restauracao garantida. A referencia valida passa a ser 'r2_epocas150'
# (MSE, janela 25 h), cujas duas execucoes pararam pelo early stopping.
BASE_R2 = {**PADRAO, 'epocas': 150}
RODADA_2 = [
    dict(nome=n, **{**PADRAO, **mud}) for n, mud in [
        ('r2_lags25_mae',   {'perda': 'mae'}),        # (pesos do ultimo epoch - invalido)
        ('r2_epocas150',    {'epocas': 150}),         # referencia valida
    ]
] + [
    dict(nome=n, **{**BASE_R2, **mud}) for n, mud in [
        ('r2_mae_epocas150',      {'perda': 'mae'}),
        ('r2_lags48_mse_e150',    {'n_lags': 48}),
        ('r2_lags48_mae_e150',    {'n_lags': 48, 'perda': 'mae'}),
    ]
]

CONFIGS = RODADA_1 + RODADA_2
SEMENTES = [42, 7]   # duas execucoes por configuracao: o treino nao e deterministico

N_AHEAD = 24
FEATURE_COLS = ['ENERGY', 'T2M', 'T2M_MAX', 'ALLSKY', 'hour_sin', 'hour_cos',
                'day_of_week_sin', 'day_of_week_cos', 'month_sin', 'month_cos',
                'is_weekend', 'HOLIDAY']   # ENERGY no indice 0, como no notebook

# ── Dados (identico ao notebook) ─────────────────────────────────────────────
df = pd.read_csv(f'{BASE}/db_building_A_features.csv', parse_dates=['DATE'], index_col='DATE')
train_df = df[df.index.year <= 2018]

scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(train_df[FEATURE_COLS].values)
E_MIN, E_RANGE = scaler.data_min_[0], scaler.data_range_[0]

# Fronteira da validacao fixada POR DATA, igual a do notebook (validation_split=0.1 com
# N_LAGS=25). Assim todas as configuracoes sao avaliadas exatamente nas mesmas horas,
# mesmo quando a janela muda.
_n_janelas_ref = len(train_scaled) - 25 - N_AHEAD + 1
INICIO_VAL = 25 + int(_n_janelas_ref * 0.9)      # indice da 1a hora prevista da validacao


def janelas(n_lags):
    """Janelas deslizantes sobre o treino, separadas em treino e validacao pela data."""
    X, y, inicio = [], [], []
    for i in range(n_lags, len(train_scaled) - N_AHEAD + 1):
        X.append(train_scaled[i - n_lags:i])
        y.append(train_scaled[i:i + N_AHEAD, 0])
        inicio.append(i)
    X, y, inicio = np.array(X, dtype='float32'), np.array(y, dtype='float32'), np.array(inicio)
    val = inicio >= INICIO_VAL
    return X[~val], y[~val], X[val], y[val]


def construir(cfg, n_features):
    u1, u2 = cfg['unidades']
    modelo = Sequential()
    modelo.add(LSTM(u1, return_sequences=True, input_shape=(cfg['n_lags'], n_features)))
    modelo.add(Dropout(cfg['dropout']))
    modelo.add(LSTM(u2))
    modelo.add(Dropout(cfg['dropout']))
    modelo.add(Dense(N_AHEAD, activation='linear'))
    modelo.compile(optimizer=Adam(learning_rate=cfg['lr']), loss=cfg['perda'], metrics=['mae'])
    return modelo


def metricas_kwh(y_norm, p_norm):
    yt = (y_norm * E_RANGE + E_MIN).ravel()
    yp = (p_norm * E_RANGE + E_MIN).ravel()
    return {'val_R2': r2_score(yt, yp),
            'val_RMSE': np.sqrt(mean_squared_error(yt, yp)),
            'val_MAE': mean_absolute_error(yt, yp),
            'val_MAPE': np.mean(np.abs((yt - yp) / yt)) * 100}


def rodar(cfg, semente, epochs=None):
    epochs = epochs or cfg.get('epocas', 100)
    tf.keras.utils.set_random_seed(semente)
    X_tr, y_tr, X_va, y_va = janelas(cfg['n_lags'])
    modelo = construir(cfg, X_tr.shape[2])
    parada = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    t0 = time.time()
    hist = modelo.fit(X_tr, y_tr, epochs=epochs, batch_size=cfg['batch'],
                      validation_data=(X_va, y_va), shuffle=False, verbose=0,
                      callbacks=[parada])
    minutos = (time.time() - t0) / 60
    # ARMADILHA DO KERAS 2.10: o restore_best_weights so devolve os pesos do melhor epoch
    # quando o early stopping DISPARA. Se o treino chega ao limite de epochs antes, o modelo
    # fica com os pesos do ultimo epoch. Restauramos manualmente nesse caso.
    if parada.stopped_epoch == 0 and parada.best_weights is not None:
        modelo.set_weights(parada.best_weights)
    resultado = metricas_kwh(y_va, modelo.predict(X_va, verbose=0))
    tf.keras.backend.clear_session()
    return {**resultado,
            'melhor_epoch': int(np.argmin(hist.history['val_loss'])) + 1,
            'epochs': len(hist.history['val_loss']),
            'minutos': round(minutos, 1),
            'n_treino': len(X_tr), 'n_val': len(X_va)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--teste', action='store_true')
    args = parser.parse_args()

    print(f'Validacao: {train_df.index[INICIO_VAL]} -> {train_df.index[-1]}')

    if args.teste:
        for cfg in (RODADA_1[1], {**RODADA_1[1], 'nome': 'lags168_teste', 'n_lags': 168}):
            r = rodar(cfg, 42, epochs=1)
            print(f"{cfg['nome']}: 1 epoch em {r['minutos']} min | val_MAPE {r['val_MAPE']:.2f}% "
                  f"| treino {r['n_treino']:,} / val {r['n_val']:,} janelas")
        raise SystemExit

    feitos = set()
    if os.path.exists(SAIDA):
        anterior = pd.read_csv(SAIDA)
        feitos = set(zip(anterior['nome'], anterior['semente']))

    for cfg in CONFIGS:
        for semente in SEMENTES:
            if (cfg['nome'], semente) in feitos:
                continue
            print(f"[{time.strftime('%H:%M')}] {cfg['nome']} semente {semente} ...", flush=True)
            r = rodar(cfg, semente)
            linha = {'nome': cfg['nome'], 'semente': semente, 'epocas': cfg.get('epocas', 100),
                     'pesos_do_melhor_epoch': True,
                     **{k: (str(v) if isinstance(v, tuple) else v) for k, v in cfg.items()
                        if k not in ('nome', 'epocas')},
                     **r}
            # Reescreve o arquivo inteiro (em vez de anexar) para que uma coluna nova numa
            # configuracao nao desalinhe as linhas antigas.
            tabela = pd.DataFrame([linha])
            if os.path.exists(SAIDA):
                tabela = pd.concat([pd.read_csv(SAIDA), tabela], ignore_index=True)
            tabela.to_csv(SAIDA, index=False)
            print(f"    val_MAPE {r['val_MAPE']:.2f}% | val_MAE {r['val_MAE']:.2f} | "
                  f"melhor epoch {r['melhor_epoch']}/{r['epochs']} | {r['minutos']} min", flush=True)
    print('Concluido.')
