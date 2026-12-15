"""Budget schedules. Repeat all prior acquisition histories, plus the paired human random draw."""
BANKS=('byol','simclr','imagenet50')
AL=('maxherding','probcover','uherding','npc')
CASES=('clean','cifar100n','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50')
BUDGETS=tuple(range(100,2001,100))+tuple(range(2500,10001,500))
PRIORITY=(100,500,1000,2000,300,1500,2500,4000,6000,8000,10000)
ORDER=PRIORITY+tuple(x for x in BUDGETS if x not in PRIORITY)
def arms(b,c):
    if b=='imagenet50' and c=='cifar100n':return ()
    return AL+(('random',) if b=='byol' and c in ('clean','cifar100n') else ())
def valid(b,c,m,n):
    return m in arms(b,c) and n in BUDGETS and not (b=='imagenet50' and c=='asym50' and m=='npc' and n>1500)
def schedule(b):
    for n in ORDER:
        for c in CASES:
            for m in arms(b,c):
                if valid(b,c,m,n):yield b,c,m,n
def warm():
    return [(b,'clean',m,n) for n in (100,500,1000,2000) for b in BANKS for m in arms(b,'clean')]
def name(cell):
    b,c,m,n=cell
    return f'{b}_{c}_{m}_{n:05d}'
