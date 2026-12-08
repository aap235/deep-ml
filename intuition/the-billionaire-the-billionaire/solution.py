def typical_person(salaries):
    # salaries: one number per person in the room, in thousands
    # return the salary of a typical person
    import numpy as np
    n = len(salaries)
    if n % 2 == 1:
        return np.sort(salaries)[n//2]
    else:
        return (np.sort(salaries)[n//2] + np.sort(salaries)[n//2 - 1])/2
