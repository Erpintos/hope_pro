from concurrent.futures import ProcessPoolExecutor
import os

def f(x):
    return x*x

print("CPUs:", os.cpu_count())

with ProcessPoolExecutor(max_workers=7) as ex:
    r = list(ex.map(f, range(10)))

print("OK multiprocessing funciona desde archivo.")