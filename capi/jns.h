/* C interface of JNavierStokes: see src/capi.jl */
#ifndef JNS_H
#define JNS_H
int jns_init(const char *setup, int fcomm);      /* setup: Julia file ending with a Sim; fcomm: MPI_Comm_c2f(comm), or -1 for MPI_COMM_WORLD */
int jns_step(void);                              /* 1: run over, 0: continue, -1: error */
double jns_time(void);
int jns_istep(void);
double *jns_field(const char *name, int n[3]);   /* local array with ghosts, column-major n[0] x n[1] x n[2] */
int jns_finalize(void);
#endif
