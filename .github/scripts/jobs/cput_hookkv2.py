import os
exec(open(os.path.join(os.path.dirname(os.path.abspath(a.out)), "../../../../../jobs/cput_hookkv.py")).read()) if False else None
from unsloth_zoo.cpu import trainer as T
C = T._checkpointing_by_batch; I = C._install; mode = os.environ["HOOKMODE"]
def inst(self):
    I(self)
    keep = {"none": (), "0": (0,), "1": (1,), "2": (2,), "all": (0, 1, 2)}[mode]
    for i, h in enumerate(self.handles):
        if i not in keep: h.remove()
    print("HOOKMODE", mode, len(self.handles), flush = True)
C._install = inst
