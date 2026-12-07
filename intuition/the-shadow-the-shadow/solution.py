def shadow(arrow, direction):
    # arrow, direction: [across, up], e.g. [3, 4] and [1, 0]
    # return how far the arrow's shadow reaches along the direction
    # (negative if it falls backward)
    import numpy as np
    dot_p = 0
    norm = 0
    n = len(arrow)
    i = 0
    while i < n:
        dot_p += arrow[i] * direction[i]
        norm += direction[i]**2
        i += 1
    norm = np.sqrt(norm)
    return dot_p/norm
    
    