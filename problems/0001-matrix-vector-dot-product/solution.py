def dot_prodact(a, b):
        n = len(a)
        i = 0
        dot_p = 0 
        while i < n:
            dot_p += a[i] * b[i]
            i += 1
        return dot_p


def matrix_dot_vector(a: list[list[int|float]], b: list[int|float]) -> list[int|float]:
    # Return a list where each element is the dot product of a row of 'a' with 'b'.
    # If the number of columns in 'a' does not match the length of 'b', return -1.
    if len(a[0]) != len(b):
        return -1
    m = len(a[0])
    c = []
    j = 0 
    while j < m:
        c.append(dot_prodact(a[j], b))
        j += 1
    return c




