"""Experiment only: give atomic-gcc.h release/acquire fences for wmb/rmb instead of the full-fence default."""
import sys
p = sys.argv[1] + "/parsec/include/parsec/sys/atomic-gcc.h"; s = open(p).read()
a = "/* Compare and Swap */\n"; assert s.count(a) == 1
s = s.replace(a, """#define PARSEC_ATOMIC_HAS_WMB
ATOMIC_STATIC_INLINE
void parsec_atomic_wmb( void )
{
    __atomic_thread_fence(__ATOMIC_RELEASE);
}

#define PARSEC_ATOMIC_HAS_RMB
ATOMIC_STATIC_INLINE
void parsec_atomic_rmb( void )
{
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
}

""" + a)
open(p, "w").write(s)
