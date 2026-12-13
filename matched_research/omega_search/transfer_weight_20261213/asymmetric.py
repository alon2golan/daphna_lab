"""Complete all arms of the paired asymmetric comparison, including the weaker ones."""
import sys
import symmetric

if __name__=="__main__":
    if len(sys.argv)==1:
        for bank,case,arm in symmetric.jobs():print(bank,"a"+case,arm)
    else:symmetric.run(int(sys.argv[1]),"asymmetric")
