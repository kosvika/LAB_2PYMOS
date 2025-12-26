# Лабораторна робота №2: Дискретне перетворення Фур'є (ДПФ)
# Мова програмування: Python

import numpy as np
import matplotlib.pyplot as plt
import time
import json
from fractions import Fraction

# Параметри
n = 10  # Номер студента у журналі
N = 10 + n  # Кількість відліків для частини I (N = 20)

# Лічильники операцій для оцінки складності алгоритму
mult_count = 0  # Лічильник операцій множення
add_count = 0   # Лічильник операцій додавання

def reset_counters():
    """Скидає лічильники операцій до нуля"""
    global mult_count, add_count
    mult_count = 0
    add_count = 0

def fourier_term_k(f, k, n_index):
    """
    Обчислює один (k-й) член ряду Фур'є для ДПФ у тригонометричній формі.
    
    Параметри:
        f: вхідний вектор сигналу
        k: індекс частоти (0, 1, 2, ..., N-1)
        n_index: індекс відліку (0, 1, 2, ..., N-1)
    
    Повертає:
        (A_k_n, B_k_n): дійсна та уявна частини k-го члена для n-го відліку
    """
    N = len(f)
    # Обчислення кута для тригонометричних функцій
    angle = 2 * np.pi * k * n_index / N
    cos_val = np.cos(angle)
    sin_val = np.sin(angle)
    
    # Підрахунок операцій (множення та додавання)
    global mult_count, add_count
    mult_count += 5  # 2*pi*k*n/N, cos, sin, два множення
    add_count += 1   # додавання в куті
    
    # Обчислення членів ряду: f[n] * cos(2πkn/N) та f[n] * sin(2πkn/N)
    A_k_n = f[n_index] * cos_val
    B_k_n = f[n_index] * sin_val
    
    return A_k_n, B_k_n

def compute_fourier_coefficient_Ck(f, k):
    """
    Обчислює коефіцієнт Фур'є C_k = A_k + j*B_k як суму ряду з N членів.
    
    Формула: C_k = (1/N) * Σ(n=0 to N-1) f[n] * exp(-j*2π*k*n/N)
    
    Параметри:
        f: вхідний вектор сигналу (f_0, f_1, ..., f_{N-1})
        k: індекс частоти (0, 1, 2, ..., N-1)
    
    Повертає:
        C_k: комплексний коефіцієнт Фур'є
    """
    N = len(f)
    A_k = 0.0  # Дійсна частина
    B_k = 0.0  # Уявна частина
    
    # Обчислюємо суму по всіх відліках
    for n in range(N):
        A_k_n, B_k_n = fourier_term_k(f, k, n)
        A_k += A_k_n
        B_k += B_k_n
    
    # Підрахунок операцій додавання
    global mult_count, add_count
    add_count += 2 * N  # N додавань для A_k та N для B_k
    mult_count += 1     # ділення на N
    
    # Нормалізація та формування комплексного коефіцієнта
    C_k = (A_k + 1j * B_k) / N
    return C_k

def compute_DFT(f):
    """
    Головна програма для обчислення ДПФ з довільною вхідною множиною значень сигналу.
    
    Обчислює всі коефіцієнти C_k для k = 0, 1, 2, ..., N-1.
    Вимірює час обчислення та кількість операцій.
    
    Параметри:
        f: вхідний вектор сигналу
    
    Повертає:
        C: масив комплексних коефіцієнтів Фур'є
        elapsed_time: час обчислення в секундах
        stats: статистика операцій (множення, додавання, загальна кількість)
    """
    N = len(f)
    reset_counters()  # Скидаємо лічильники перед обчисленням
    
    start_time = time.time()  # Початок вимірювання часу
    C = np.zeros(N, dtype=complex)
    
    # Обчислюємо коефіцієнт для кожної частоти k
    for k in range(N):
        C[k] = compute_fourier_coefficient_Ck(f, k)
    
    elapsed_time = time.time() - start_time  # Кінець вимірювання часу
    
    # Формування статистики
    stats = {
        'multiplications': mult_count,
        'additions': add_count,
        'total_operations': mult_count + add_count,
        'time_seconds': elapsed_time
    }
    
    return C, elapsed_time, stats

def plot_amplitude_phase_spectrum(C, N):
    """
    Побудова графіків спектру амплітуд та фаз для N.
    
    Параметри:
        C: масив комплексних коефіцієнтів Фур'є
        N: кількість відліків
    """
    # Обчислення амплітуд (модулів) та фаз (аргументів) коефіцієнтів
    amplitudes = np.abs(C)  # |C_k| = sqrt(Re(C_k)² + Im(C_k)²)
    phases = np.angle(C)     # arg(C_k) = atan2(Im(C_k), Re(C_k))
    k = np.arange(N)        # Індекси частот
    
    # Створення графіків (2 підграфіки один під одним)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Графік спектру амплітуд
    ax1.stem(k, amplitudes, basefmt=" ")
    ax1.set_xlabel('k')
    ax1.set_ylabel('|C_k|')
    ax1.set_title(f'Спектр амплітуд ДПФ (N={N})')
    ax1.grid(True, alpha=0.3)
    
    # Графік спектру фаз
    ax2.stem(k, phases, basefmt=" ")
    ax2.set_xlabel('k')
    ax2.set_ylabel('arg(C_k)')
    ax2.set_title(f'Спектр фаз ДПФ (N={N})')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('dft_amplitude_phase_spectrum.png', dpi=300, bbox_inches='tight')
    plt.show()

def generate_binary_samples(N_binary):
    """
    Генерує набір з 8 рівновіддалених відліків s(nTδ) на основі числа N у двійковій системі.
    
    Для парного n вставляє 0 в 8-й розряд, для непарного - 1.
    
    Параметри:
        N_binary: число N = 96 + n (для n=10 це 106)
    
    Повертає:
        samples: масив з 8 відліків (0 або 1)
    """
    # Перетворюємо N у двійкову систему
    binary_str = format(N_binary, 'b')
    
    # Визначаємо значення біта для 8-го розряду
    if n % 2 == 0:  # Парне n
        bit_value = '0'
    else:  # Непарне n
        bit_value = '1'
    
    # Вставляємо біт у 8-й розряд
    if len(binary_str) >= 8:
        binary_list = list(binary_str)
        binary_list[7] = bit_value  # 8-й розряд (індекс 7)
        binary_str = ''.join(binary_list)
    else:
        # Якщо число коротше 8 розрядів, доповнюємо нулями
        binary_str = binary_str.zfill(8)
        binary_list = list(binary_str)
        binary_list[7] = bit_value
        binary_str = ''.join(binary_list)
    
    # Беремо останні 8 розрядів
    binary_str = binary_str[-8:]
    
    # Конвертуємо в масив відліків
    samples = np.array([int(bit) for bit in binary_str])
    
    return samples

def angle_to_pi_string(angle_rad):
    """
    Конвертує кут з радіанів у зручне представлення через π.
    
    Параметри:
        angle_rad: кут в радіанах
    
    Повертає:
        Рядок виду "π/4", "2π/3", тощо
    """
    if abs(angle_rad) < 1e-10:
        return "0"
    
    # Нормалізуємо кут до діапазону [-π, π]
    angle_rad = np.arctan2(np.sin(angle_rad), np.cos(angle_rad))
    
    # Обчислюємо співвідношення angle/π
    ratio = angle_rad / np.pi
    
    # Спробуємо знайти просту дріб
    from fractions import Fraction
    frac = Fraction(ratio).limit_denominator(32)
    
    if abs(frac - ratio) < 0.01:  # Якщо знайдено гарне наближення
        if frac.numerator == 0:
            return "0"
        elif frac.denominator == 1:
            if frac.numerator == 1:
                return "π"
            elif frac.numerator == -1:
                return "-π"
            else:
                return f"{frac.numerator}π"
        else:
            if frac.numerator == 1:
                return f"π/{frac.denominator}"
            elif frac.numerator == -1:
                return f"-π/{frac.denominator}"
            else:
                return f"{frac.numerator}π/{frac.denominator}"
    else:
        # Якщо не знайдено простий дріб, виводимо десятковий
        return f"{ratio:.4f}π"

def format_complex_in_pi(c, modulus, argument):
    """
    Форматує комплексне число у вигляді |c|*exp(j*arg) з arg в термінах π.
    
    Параметри:
        c: комплексне число
        modulus: модуль числа
        argument: аргумент в радіанах
    
    Повертає:
        Рядок форматованого виразу
    """
    arg_str = angle_to_pi_string(argument)
    if abs(modulus) < 1e-10:
        return "0"
    elif arg_str == "0":
        return f"{modulus:.6f}"
    else:
        return f"{modulus:.6f}*exp(j*{arg_str})"

def get_detailed_analog_expression(C, T=1.0):
    """
    Створює детальний вираз аналогового сигналу s(t) з розписом cos та sin.
    
    Параметри:
        C: комплексні коефіцієнти ДПФ
        T: період
    
    Повертає:
        Рядок з детальним виразом
    """
    N = len(C)
    lines = []
    lines.append("s(t) = Re[Σ(n=0 to 7) C_n * exp(j*2πnt/T)]")
    lines.append("")
    lines.append("Розпишемо детально:")
    lines.append("")
    
    for n_idx in range(N):
        A_n = np.real(C[n_idx])
        B_n = np.imag(C[n_idx])
        modulus = np.abs(C[n_idx])
        argument = np.angle(C[n_idx])
        
        lines.append(f"n={n_idx}:")
        lines.append(f"  C_{n_idx} = {A_n:.6f} + j*{B_n:.6f}")
        lines.append(f"  |C_{n_idx}| = {modulus:.6f}")
        lines.append(f"  arg(C_{n_idx}) = {angle_to_pi_string(argument)}")
        
        if n_idx == 0:
            lines.append(f"  C_{n_idx} * exp(j*2π*{n_idx}*t/{T}) = {A_n:.6f}")
        else:
            # Розписуємо exp(j*2πnt/T) = cos(2πnt/T) + j*sin(2πnt/T)
            lines.append(f"  C_{n_idx} * exp(j*2π*{n_idx}*t/{T}) = C_{n_idx} * [cos(2π*{n_idx}*t/{T}) + j*sin(2π*{n_idx}*t/{T})]")
            lines.append(f"  = ({A_n:.6f} + j*{B_n:.6f}) * [cos(2π*{n_idx}*t) + j*sin(2π*{n_idx}*t)]")
            
            # Розкриваємо дужки
            real_cos = A_n  # коеф при cos
            real_sin = -B_n  # коеф при sin (з множенням j*j=-1)
            lines.append(f"  = {real_cos:.6f}*cos(2π*{n_idx}*t) + {real_sin:.6f}*sin(2π*{n_idx}*t) + j*[...]")
        
        lines.append("")
    
    lines.append("Підсумовуючи дійсні частини:")
    terms = []
    for n_idx in range(N):
        A_n = np.real(C[n_idx])
        B_n = np.imag(C[n_idx])
        
        if n_idx == 0:
            terms.append(f"{A_n:.6f}")
        else:
            terms.append(f"{A_n:.6f}*cos({n_idx*2}πt) + {-B_n:.6f}*sin({n_idx*2}πt)")
    
    lines.append("s(t) = " + " + ".join(terms))
    
    return "\n".join(lines)

def reconstruct_analog_signal(C, t, T):
    """
    Відтворює аналоговий сигнал s(t) на основі коефіцієнтів ДПФ.
    
    Формула: s(t) = Re[Σ(n=0 to N-1) C_n * exp(j*2π*n*t/T)]
    
    Параметри:
        C: комплексні коефіцієнти ДПФ
        t: масив моментів часу
        T: період дискретизованого сигналу
    
    Повертає:
        s_t: відтворений аналоговий сигнал
    """
    N = len(C)
    s_t = np.zeros_like(t, dtype=complex)
    
    # Сума всіх гармонік для кожного моменту часу
    for n_idx in range(N):
        omega_n = 2 * np.pi * n_idx / T  # Кутова частота
        s_t += C[n_idx] * np.exp(1j * omega_n * t)
    
    return np.real(s_t)  # Беремо тільки дійсну частину

def compute_IDFT(C):
    """
    Обчислює обернене (зворотнє) дискретне перетворення Фур'є (ОДПФ).
    
    Формула: s(n) = (1/N) * Σ(k=0 to N-1) C_k * exp(j*2π*k*n/N)
    
    Параметри:
        C: комплексні коефіцієнти ДПФ
    
    Повертає:
        s: відліки дискретизованого сигналу s(nTδ)
    """
    N = len(C)
    s = np.zeros(N, dtype=complex)
    
    # Для кожного відліку n обчислюємо суму по всіх частотах k
    for n in range(N):
        for k in range(N):
            angle = 2 * np.pi * k * n / N
            s[n] += C[k] * np.exp(1j * angle)
        s[n] = s[n] / N  # Нормалізація
    
    return np.real(s)  # Беремо тільки дійсну частину

def analytical_expression_sample_0_1(C):
    """
    Записує аналітичні вирази відліків s(nTδ) при n=0,1.
    
    Параметри:
        C: комплексні коефіцієнти ДПФ
    
    Повертає:
        (expr_0, expr_1): аналітичні вирази для n=0 та n=1
    """
    N = len(C)
    
    expr_0 = "s(0) = (1/N) * ["
    terms_0 = []
    for k in range(N):
        C_k_real = np.real(C[k])
        C_k_imag = np.imag(C[k])
        if abs(C_k_imag) < 1e-10:  # Якщо уявна частина майже нуль
            terms_0.append(f"{C_k_real:.6f}")
        else:
            sign = "+" if C_k_imag >= 0 else ""
            terms_0.append(f"({C_k_real:.6f} {sign} {C_k_imag:.6f}j)")
    expr_0 += " + ".join(terms_0) + "]"
    
    # Аналітичний вираз для n=1: s(Tδ) = (1/N) * [C_0 + C_1*exp(j*2π/N) + ...],
    # де аргументи експонент виражені у кратних π
    expr_1 = "s(Tδ) = (1/N) * ["
    terms_1 = []
    for k in range(N):
        angle = 2 * np.pi * k / N
        C_k_real = np.real(C[k])
        C_k_imag = np.imag(C[k])
        angle_str = angle_to_pi_string(angle)

        if abs(C_k_imag) < 1e-10:
            coeff_str = f"{C_k_real:.6f}"
        else:
            sign = "+" if C_k_imag >= 0 else "-"
            coeff_str = f"({C_k_real:.6f} {sign} {abs(C_k_imag):.6f}j)"

        if k == 0:
            terms_1.append(coeff_str)
        else:
            terms_1.append(f"{coeff_str} * exp(j*{angle_str})")
    expr_1 += " + ".join(terms_1) + "]"
    
    return expr_0, expr_1

# ============================================================================
# ГОЛОВНА ПРОГРАМА
# ============================================================================

print("=" * 80)
print("ЛАБОРАТОРНА РОБОТА №2: ДИСКРЕТНЕ ПЕРЕТВОРЕННЯ ФУР'Є")
print("=" * 80)
print(f"Номер студента: n = {n}")
print(f"N = 10 + n = {N}")
print()

# ============================================================================
# ЧАСТИНА I: ДПФ у тригонометричній формі
# ============================================================================

print("ЧАСТИНА I: ДПФ у тригонометричній формі")
print("-" * 80)

# Генерація довільного вхідного вектора
np.random.seed(42)  # Фіксуємо seed для відтворюваності результатів
f_input = np.random.rand(N) * 2 - 1  # Випадкові значення від -1 до 1

print(f"Вхідний вектор f (N={N}):")
print(f_input)
print()

# Обчислення ДПФ
print("Обчислення ДПФ...")
C_DFT, elapsed_time, stats = compute_DFT(f_input)

print(f"Час обчислення: {elapsed_time:.6f} секунд")
print(f"Множення: {stats['multiplications']}")
print(f"Додавання: {stats['additions']}")
print(f"Всього операцій: {stats['total_operations']}")
print()

# Виведення перших 5 коефіцієнтів (у тому числі аргументи в одиницях π)
print("Коефіцієнти Фур'є C_k (перші 5):")
print(f"{'k':<5} {'Re(C_k)':<15} {'Im(C_k)':<15} {'|C_k|':<15} {'arg(C_k) рад':<15} {'arg(C_k) π':<15}")
print("-" * 90)
for k in range(min(5, N)):
    Ck = C_DFT[k]
    mod = np.abs(Ck)
    arg = np.angle(Ck)
    arg_pi_str = angle_to_pi_string(arg)
    print(f"{k:<5} {np.real(Ck):<15.6f} {np.imag(Ck):<15.6f} {mod:<15.6f} {arg:<15.6f} {arg_pi_str:<15}")
print()

# Побудова графіків спектру амплітуд та фаз
print("Побудова графіків...")
plot_amplitude_phase_spectrum(C_DFT, N)
print("Графіки збережено: dft_amplitude_phase_spectrum.png")
print()

# ============================================================================
# ЧАСТИНА II: Відтворення аналогового сигналу
# ============================================================================

print("ЧАСТИНА II: Відтворення аналогового сигналу")
print("-" * 80)

N_binary = 96 + n  # N = 106 для n=10
print(f"N для частини II: {N_binary}")

# Генерація 8 відліків на основі двійкового представлення
samples_8 = generate_binary_samples(N_binary)
print(f"Двійкове представлення: {format(N_binary, 'b')}")
print(f"8 відліків s(nTδ): {samples_8}")
print()

# Обчислення комплексних коефіцієнтів ДПФ для 8 відліків
print("Обчислення коефіцієнтів ДПФ...")
C_part2, _, _ = compute_DFT(samples_8)

# Обчислення модулів та аргументів
moduli = np.abs(C_part2)
arguments = np.angle(C_part2)

# Виведення таблиці коефіцієнтів
print("Коефіцієнти C_n, |C_n|, arg(C_n):")
print(f"{'n':<5} {'Re(C_n)':<15} {'Im(C_n)':<15} {'|C_n|':<15} {'arg(C_n) рад':<15} {'arg(C_n) π':<15}")
print("-" * 90)
for n_idx in range(len(C_part2)):
    arg_pi_str = angle_to_pi_string(arguments[n_idx])
    print(f"{n_idx:<5} {np.real(C_part2[n_idx]):<15.6f} {np.imag(C_part2[n_idx]):<15.6f} "
          f"{moduli[n_idx]:<15.6f} {arguments[n_idx]:<15.6f} {arg_pi_str:<15}")
print()

# Відтворення аналогового сигналу
T_period = 1.0  # Період дискретизованого сигналу
t_analog = np.linspace(0, T_period, 1000)  # 1000 точок для плавного графіка
s_analog = reconstruct_analog_signal(C_part2, t_analog, T_period)

# Виведення виразу аналогового сигналу
print("=" * 80)
print("ДЕТАЛЬНИЙ ВИРАЗ АНАЛОГОВОГО СИГНАЛУ s(t)")
print("=" * 80)
detailed_expression = get_detailed_analog_expression(C_part2, T_period)
print(detailed_expression)
print("=" * 80)
print()

# Побудова графіка часової залежності
plt.figure(figsize=(12, 6))
plt.plot(t_analog, s_analog, 'b-', linewidth=2, label='s(t)')
plt.scatter(np.linspace(0, T_period, 8), samples_8, color='red', s=100, zorder=5, label='Відліки')
plt.xlabel('Час t')
plt.ylabel('s(t)')
plt.title('Відтворений аналоговий сигнал s(t)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('reconstructed_analog_signal.png', dpi=300, bbox_inches='tight')
plt.show()
print("Графік збережено: reconstructed_analog_signal.png")
print()

# ============================================================================
# ЧАСТИНА III: Обернене ДПФ (ОДПФ)
# ============================================================================

print("ЧАСТИНА III: Обернене ДПФ (ОДПФ)")
print("-" * 80)

# Обчислення відліків через ОДПФ
print("Обчислення відліків через ОДПФ...")
s_reconstructed = compute_IDFT(C_part2)

# Виведення відліків
print("Відліки s(nTδ) для n = 0..7:")
for n_idx in range(len(s_reconstructed)):
    print(f"  s({n_idx}Tδ) = {s_reconstructed[n_idx]:.10f}")
print()

# Порівняння з оригінальними відліками
print("Порівняння з оригіналом:")
print(f"{'n':<5} {'Оригінал':<15} {'ОДПФ':<15} {'Різниця':<15}")
print("-" * 50)
for n_idx in range(len(samples_8)):
    diff = abs(samples_8[n_idx] - s_reconstructed[n_idx])
    print(f"{n_idx:<5} {samples_8[n_idx]:<15.6f} {s_reconstructed[n_idx]:<15.6f} {diff:<15.10f}")
print()

# Аналітичні вирази для n=0 та n=1
print("Аналітичні вирази для n=0,1:")
expr_0, expr_1 = analytical_expression_sample_0_1(C_part2)
print(f"\ns(0) = {s_reconstructed[0]:.10f}")
print(f"Вираз: {expr_0}")
print(f"\ns(Tδ) = {s_reconstructed[1]:.10f}")
print(f"Вираз: {expr_1}")
print()

# ============================================================================
# Збереження результатів
# ============================================================================

# Формування структури даних для збереження
results = {
    'part1': {
        'N': N,
        'input_vector': f_input.tolist(),
        'coefficients': [{'real': float(np.real(c)), 'imag': float(np.imag(c))} for c in C_DFT],
        'statistics': stats
    },
    'part2': {
        'N_binary': N_binary,
        'binary_representation': format(N_binary, 'b'),
        'samples_8': samples_8.tolist(),
        'coefficients': [{'real': float(np.real(c)), 'imag': float(np.imag(c)), 
                        'modulus': float(abs(c)), 'argument': float(np.angle(c))} 
                       for c in C_part2]
    },
    'part3': {
        'reconstructed_samples': s_reconstructed.tolist(),
        'analytical_expressions': {
            's_0': expr_0,
            's_1': expr_1
        }
    }
}

# Збереження у JSON файл
with open('lab2_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=4, ensure_ascii=False)

print("=" * 80)
print("Результати збережено: lab2_results.json")
print("=" * 80)
