import importlib.util
import sys

import torch

path = sys.argv[1]
spec = importlib.util.spec_from_file_location('_C', path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
names = sorted(n for n in dir(m) if ('direct' in n) or ('prewarm' in n))
print('IMPORT_OK', names)
for n in names:
    print('ATTR', n, type(getattr(m, n)).__name__)
