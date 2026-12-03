"""Use the existing native runner unchanged for the separately registered sixth arm."""
import native_pool

native_pool.METHODS=('inner_bootstrap_support',)
native_pool.TASKS=[(seed,c,m) for seed,_ in native_pool.POOLS for c in native_pool.CASES for m in native_pool.METHODS]

if __name__=='__main__':
    native_pool.main()
