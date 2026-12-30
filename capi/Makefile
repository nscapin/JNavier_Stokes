# make JULIA_DIR=<julia install>   (default: the julia found in PATH)
JULIA_DIR ?= $(shell julia -e 'print(dirname(Sys.BINDIR))')
CC = /usr/bin/mpicc
JFLAGS = -I$(JULIA_DIR)/include/julia -L$(JULIA_DIR)/lib -Wl,-rpath,$(JULIA_DIR)/lib -ljulia

all: libjns.so driver

libjns.so: libjns.c jns.h
	$(CC) -O2 -fPIC -shared -o $@ libjns.c $(JFLAGS)

# -fPIC keeps the MPI objects (MPI_SUM, MPI_DOUBLE, ...) in libmpi: without it the executable gets copies
# of them (copy relocations) and the solver, which finds them in libmpi, sees uninitialised ones
driver: driver.c jns.h libjns.so
	$(CC) -O2 -fPIC -o $@ driver.c -L. -Wl,-rpath,'$$ORIGIN' -ljns

clean:
	rm -f libjns.so driver
