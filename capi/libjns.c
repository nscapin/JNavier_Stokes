/* Starts Julia inside the calling program and forwards the jns_* calls to JNavierStokes.CAPI.
   The package environment is taken from JULIA_PROJECT. */
#include <stdio.h>
#include <julia.h>
#include "jns.h"

static int (*p_init)(const char *, int);
static int (*p_step)(void);
static double (*p_time)(void);
static int (*p_istep)(void);
static double *(*p_field)(const char *, int *);
static int (*p_finalize)(void);

static int failed(void)
{
  jl_value_t *e = jl_exception_occurred();
  if (!e)
    return 0;
  jl_call2(jl_get_function(jl_base_module, "showerror"), jl_stderr_obj(), e);
  jl_printf(jl_stderr_stream(), "\n");
  return 1;
}

int jns_init(const char *namelist, int fcomm)
{
  if (!jl_is_initialized())
    jl_init();
  jl_value_t *v = jl_eval_string("using JNavierStokes; JNavierStokes.CAPI.pointers()");
  if (failed() || !v)
    return 1;
  void **p = (void **) jl_array_data(v, void *);
  p_init = p[0]; p_step = p[1]; p_time = p[2]; p_istep = p[3]; p_field = p[4]; p_finalize = p[5];
  return p_init(namelist, fcomm);
}

int jns_step(void) { return p_step(); }
double jns_time(void) { return p_time(); }
int jns_istep(void) { return p_istep(); }
double *jns_field(const char *name, int n[3]) { return p_field(name, n); }

int jns_finalize(void)
{
  int r = p_finalize();
  jl_atexit_hook(r);
  return r;
}
