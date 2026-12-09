import run
from threadpoolctl import threadpool_limits,threadpool_info
with threadpool_limits(limits=1,user_api='blas'):
    assert all(t['num_threads']==1 for t in threadpool_info() if t['user_api']=='blas')
    run.main()
