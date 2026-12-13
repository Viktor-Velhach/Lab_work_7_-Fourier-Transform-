"""Обробка, спектральний аналіз та візуалізація даних при вирішенні інженерних задач
Вельгач Віктор
ЕІР30
Варіант 5"""

import time
import numpy as np
import matplotlib.pyplot as plt

# Глобальні налаштування стилю звіту
plt.rcParams["figure.figsize"] = (12.5, 8.5)
plt.rcParams["font.size"] = 10
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.linestyle"] = ":"
plt.rcParams["grid.alpha"] = 0.7

# ===== Модуль реалізації ДПФ (пряме дискретне перетворення Фур'є) =====
def dft_matrix(x: np.ndarray) -> np.ndarray:
    """Еталон векторизованого прямого ДПФ без циклів (через Broadcasting).
    Ця функція вже була в шаблоні, я її не чіпав.
    Будує матрицю поворотних множників W (N x N) і множить її на сигнал."""
    N = x.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return W @ x

# ===== Модуль відновлення сигналу з використанням перших M гармонік (обернене ДПФ) =====
def idft_approx(X: np.ndarray, M: int) -> np.ndarray:
    """Відновлення дійсного сигналу за першими M гармоніками.
    (Хід роботи, пункт 2: ця функція дописана самостійно)
    Спочатку обнуляє всі гармоніки, крім перших M (і дзеркальних до них),
    потім робить обернене ДПФ і повертає тільки дійсну частину."""
    X_trunc = np.zeros_like(X, dtype=np.complex128)
    X_trunc[0] = X[0]
    X_trunc[1:M+1] = X[1:M+1]
    X_trunc[-M:] = X[-M:]   #we also need the mirrored half, otherwise the signal won't be real
    N = X.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(2j * np.pi * k * n / N)   #same as in dft_matrix but with plus
    return np.real(W @ X_trunc) / N      #np.real just throws away the tiny 1e-16j junk

# ===== Модуль реалізації ШПФ (рекурсивний алгоритм Кулі — Тьюкі) =====
def fft_recursive(x: np.ndarray) -> np.ndarray:
    """Рекурсивний алгоритм ШПФ (Кулі — Тьюкі) для N = 2^p.
    (Хід роботи, пункт 3: ця функція дописана самостійно)
    Ділить сигнал на парні та непарні відліки, рахує ШПФ для кожної половини
    (рекурсивно) і склеює результат «метеликом»."""
    N = x.size
    if N <= 1:   #stop here, fft of one number is the number itself
        return x.astype(np.complex128)
    even = fft_recursive(x[::2])
    odd = fft_recursive(x[1::2])
    factor = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
    return np.concatenate([even + factor, even - factor])

def main():
    """Головна функція: тут по черзі виконуються всі пункти ходу роботи."""

    # ===== Модуль генерації та збереження вимірів сигналу (Хід роботи, пункт 1) =====
    N = 256
    T = 1.0
    t = np.linspace(0, T, N, endpoint=False)
    x0 = (1.5 + 0.7*np.cos(2*np.pi*2*t)) * np.sin(2*np.pi*24*t)   #чистий сигнал варіанту 5
    rng = np.random.default_rng(seed=5)
    x = x0 + rng.normal(0, 0.15, N)   #додаємо шум, sigma = 0.15

    np.savez('signal_data.npz', t=t, x=x)
    data = np.load('signal_data.npz')
    print('Дані зчитались правильно:', np.allclose(data['x'], x))
    x = data['x']

    # ===== Модуль застосування ДПФ та відновлення за гармоніками (Хід роботи, пункт 2) =====
    X = dft_matrix(x)
    #sanity check: at M = N//2 we keep all harmonics, so we must get x back
    print('Повне відновлення при M = N/2 збігається з x:', np.allclose(idft_approx(X, N//2), x))

    # ===== Модуль перевірки ДПФ і ШПФ за еталоном np.fft.fft (Хід роботи, пункт 3) =====
    dft_ok = np.allclose(X, np.fft.fft(x))
    fft_ok = np.allclose(fft_recursive(x), np.fft.fft(x))
    print('ДПФ збігається з np.fft.fft:', dft_ok)
    print('ШПФ збігається з np.fft.fft:', fft_ok)

    # ===== Модуль порівняння швидкодії ДПФ і ШПФ на N = 1024 (Хід роботи, пункт 3) =====
    x_big = rng.normal(size=1024)
    start = time.perf_counter()
    for i in range(10):
        dft_matrix(x_big)
    t_dft = (time.perf_counter() - start) / 10 * 1000   #ms per one run

    start = time.perf_counter()
    for i in range(10):
        fft_recursive(x_big)
    t_fft = (time.perf_counter() - start) / 10 * 1000
    print(f'ДПФ: {t_dft:.2f} мс, ШПФ: {t_fft:.2f} мс, ШПФ швидше в {t_dft/t_fft:.1f} разів')

    # ===== Модуль дослідження похибки апроксимації RMSE від кількості гармонік (Хід роботи, пункт 4) =====
    rmse_max = 0.18
    M_list = list(range(1, N//2 + 1))
    rmse = []
    for M in M_list:
        x_rec = idft_approx(X, M)
        rmse.append(np.sqrt(np.mean((x - x_rec) ** 2)))

    #шукаємо перше M, де RMSE вже не перевищує поріг
    M_opt = N // 2   #in case the threshold is never reached
    for i in range(len(rmse)):
        if rmse[i] <= rmse_max:
            M_opt = M_list[i]
            break
    print('M_opt =', M_opt, '  RMSE =', round(rmse[M_opt-1], 4))

main()