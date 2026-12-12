"""Single weighted target count shared by the portable and original banks."""
import ast
import hashlib

import numpy as np


def probcover_weighted(src):
    assert hashlib.sha256(src.read_bytes()).hexdigest()=="7be124e6335b3a3be5ac59a5fe5086c32f9a5437cf2f1772815439f29ceb6e92"
    source=src.read_text()
    cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=="ProbCover")
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="select_samples")
    code=ast.get_source_segment(source,fn)
    expr="np.bincount(cur_df.x, minlength=len(self.relevant_indices))"
    assert code.count(expr)==1
    stats={"fallback":0}
    def count(rows,values,size):
        result=np.bincount(rows,weights=values,minlength=size)
        if not result.any():
            result=np.bincount(rows,minlength=size)
            if not result.any():
                raise ValueError("The entire eligible radius graph is covered.")
            stats["fallback"]+=1
        return result
    scope={"np":np,"count":count}
    code=code.replace(expr,"count(cur_df.x,self.omega[cur_df.y.to_numpy()],len(self.relevant_indices))")
    exec(compile(code,str(src),"exec"),scope)
    return scope["select_samples"],stats
