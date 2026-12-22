"""Experiment only: a flush task writes nothing, so it does not make a new version of the data."""
import sys
p = sys.argv[1] + "/parsec/interfaces/dtd/insert_function.c"; s = open(p).read()
a = "        if( (NULL != written) && (written == current_task->super.data[current_dep].data_in) &&\n"
assert s.count(a) == 1
open(p, "w").write(s.replace(a, "        if( (PARSEC_DTD_FLUSH_TC_ID != current_task->super.task_class->task_class_id) &&\n            (NULL != written) && (written == current_task->super.data[current_dep].data_in) &&\n"))
