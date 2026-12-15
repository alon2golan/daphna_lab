from walk import first_hit,transition,weight
import numpy as np
from itertools import product
near=np.array([[1,2],[0,3],[3,4],[0,2],[1,3],[0,6],[5,0]])
t=transition(near)
ids=np.array([1,3])
labels=np.array([0,1])
for n in [1,2,4]:
    p=first_hit(t,ids,labels,n)
    expected=np.zeros_like(p)
    for start in range(len(near)):
        for path in product([0,1],repeat=n):
            i=start
            for step in path:
                if i in ids:break
                i=near[i,step]
            if i in ids:expected[start,int(i==3)]+=2**(-n)
    np.testing.assert_allclose(p,expected)
v=np.array([[.1,.3],[0,0],[.2,.1]])
np.testing.assert_array_equal(weight(v,[0,1,0],'walk'),[75000,100000,33333])
np.testing.assert_array_equal(weight(v,[0,1,0],'rival'),[50000,100000,0])
print('Matched exact enumeration of all first-hit paths and both weight rules.')
