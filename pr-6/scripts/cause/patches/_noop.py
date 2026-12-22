"""Experiment only: tasks whose body does nothing do not make a new version of the data."""
import sys
def patch(src, placeholder, flush):
    p = src + "/parsec/interfaces/dtd/insert_function.c"; s = open(p).read()
    a = "        if( (NULL != written) && (written == current_task->super.data[current_dep].data_in) &&\n"
    assert s.count(a) == 1
    c = []
    if flush: c.append("(PARSEC_DTD_FLUSH_TC_ID != current_task->super.task_class->task_class_id)")
    if placeholder: c.append("((void*)fake_first_out_body != (void*)((parsec_dtd_task_class_t*)current_task->super.task_class)->cpu_func_ptr)")
    s = s.replace(a, "        if( " + " &&\n            ".join(c) + " &&\n            (NULL != written) && (written == current_task->super.data[current_dep].data_in) &&\n")
    b = "/* Prepare_output function */\nint\noutput_data_of_dtd_task("
    assert s.count(b) == 1
    s = s.replace(b, "int fake_first_out_body(parsec_execution_stream_t *es, parsec_task_t *this_task);\n\n" + b)
    open(p, "w").write(s)
