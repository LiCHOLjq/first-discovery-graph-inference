import sys,inspect,json
sys.path.insert(0,'deps')
import torch,pyg_lib
print(torch.__version__,pyg_lib.__version__)
print(inspect.signature(pyg_lib.sampler.neighbor_sample))
print(torch.ops.pyg.neighbor_sample._schemas)
