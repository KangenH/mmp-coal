import torch
import sys
import uuid
from multiprocessing import Pool

dev = 'cuda:1' if torch.cuda.is_available() else 'cpu'
to_np = lambda t: t.detach().cpu().numpy()
tnsr_dict = lambda d: {k: tnsr(v) for k, v in d.items()}

def load_nn(model, state_dict_file):
    model.load_state_dict(torch.load(state_dict_file))
    return model

def globalize(func):
    def result(*args, **kwargs):
        return func(*args, **kwargs)
    result.__name__ = result.__qualname__ = uuid.uuid4().hex
    setattr(sys.modules[result.__module__], result.__name__, result)
    return result

import multiprocessing
def pool_map(f, arr, n_procs=32):
    res = None
    func_global = globalize(f)
    with multiprocessing.Pool(processes=n_procs) as pool:
        res = pool.map(func_global, arr)
    return res

def pool_starmap(f, arr, n_procs=32):
    res = None
    func_global = globalize(f)
    with multiprocessing.Pool(processes=n_procs) as pool:
        res = pool.starmap(func_global, arr)
    return res