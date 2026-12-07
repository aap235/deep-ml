
def orthogonal_projection(v, L):
    """
    Compute the orthogonal projection of vector v onto line L.

    :param v: The vector to be projected
    :param L: The line vector defining the direction of projection
    :return: List representing the projection of v onto L
    """
    import numpy as np
    n = len(v)
    i = 0
    dot_p = 0
    norm = 0
    while i < n:
        dot_p += v[i] * L[i]
        norm += L[i]**2
        i += 1
    norm = norm
    scale = dot_p / norm
    return  [component * scale for component in L]

    
