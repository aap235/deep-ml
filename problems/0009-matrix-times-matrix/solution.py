import numpy as np # Оставил импорт, хотя он не используется в логике ниже

def dot_prodact(a, b):
    n = len(a)
    if n != len(b):
        return -1 # Или raise ValueError, но по условию задачи лучше вернуть сигнал ошибки
    i = 0
    dot_p = 0 
    while i < n:
        dot_p += a[i] * b[i]
        i += 1
    return dot_p

def matrix_dot_vector(a_row: list[int|float], b_col: list[int|float]) -> int|float:
    # Проверка размерности
    if len(a_row) != len(b_col):
        return -1
    
    return dot_prodact(a_row, b_col)

def matrixmul(a: list[list[int|float]], b: list[list[int|float]]) -> list[list[int|float]]:
    # Проверка совместимости: кол-во столбцов A == кол-ву строк B
    if not a or not b or not a[0]:
        return []
        
    cols_a = len(a[0])
    rows_b = len(b)
    
    if cols_a != rows_b:
        return -1
    
    rows_a = len(a)
    cols_b = len(b[0])
    
    # Транспонируем B один раз, чтобы удобно брать столбцы как строки
    # zip(*b) возвращает итератор кортежей. Преобразуем в список списков для удобства
    b_transposed = [list(row) for row in zip(*b)]
    
    c = []
    i = 0
    while i < rows_a: # Проходим по СТРОКАМ матрицы A
        new_row = []
        j = 0
        while j < cols_b: # Проходим по СТОЛБЦАМ матрицы B (которые стали строками в b_transposed)
            # Берем i-ю строку из A и j-ю строку из транспонированной B (это j-й столбец исходной B)
            product = matrix_dot_vector(a[i], b_transposed[j])
            if product == -1: # Обработка ошибки внутри
                 return -1
            new_row.append(product)
            j += 1
        c.append(new_row)
        i += 1
        
    return c
