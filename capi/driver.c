/* Runs a case from C and computes the kinetic energy from the fields in place.
   mpirun -n <np> ./driver input.nml */
#include <stdio.h>
#include <mpi.h>
#include "jns.h"

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (jns_init(argc > 1 ? argv[1] : "input.nml", MPI_Comm_c2f(MPI_COMM_WORLD)))
    MPI_Abort(MPI_COMM_WORLD, 1);
  int done = 0;
  while (!done) {
    done = jns_step();
    if (done < 0)
      MPI_Abort(MPI_COMM_WORLD, 1);
    int n[3];
    double *u = jns_field("u", n), *v = jns_field("v", n), e = 0.;
    for (int k = 1; k < n[2] - 1; k++)
      for (int j = 1; j < n[1] - 1; j++)
        for (int i = 1; i < n[0] - 1; i++) {
          int q = i + n[0]*(j + n[1]*k);
          e += 0.5*(u[q]*u[q] + v[q]*v[q]);
        }
    double et;
    MPI_Allreduce(&e, &et, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0)
      printf("driver: step %d time %.6e sum(u^2 + v^2)/2 = %.10e\n", jns_istep(), jns_time(), et);
  }
  jns_finalize();
  MPI_Finalize();
  return 0;
}
