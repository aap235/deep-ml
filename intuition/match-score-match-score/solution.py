def match(taste, movie):
    n = len(taste)
    dot_p = 0
    i = 0
    while i < n:
        dot_p += taste[i]*movie[i]
        i += 1
    return dot_p
