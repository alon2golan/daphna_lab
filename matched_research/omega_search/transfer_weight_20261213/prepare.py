import sys
from encoders import EXTRA,prepare

if __name__=="__main__":
    prepare(EXTRA[int(sys.argv[1])])
