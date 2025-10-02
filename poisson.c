#include <stdbool.h>
#include <stdlib.h>
#include <stdio.h>
#include <pthread.h>

/**
 * poisson.c
 * Implementation of a Poisson solver.
 *
 * This template handles the basic program launch, argument parsing, and memory
 * allocation required to implement the solver *at its most basic level*. You
 * will likely need to allocate more memory, add threading support, account for
 * cache locality, etc...
 *
 * TODO:
 * 1 - Read through this example, understand what it does and what it gives you
 *     to work with.
 * 2 - Implement the basic algorithm and get a correct output.
 * 3 - Add a timer to track how long your execution takes.
 * 4 - Profile your solution and identify weaknesses.
 * 5 - Improve it!
 * 6 - Remember that this is now *your* code and *you* should modify it however
 *     needed to solve the assignment.
 *
 * See the lab notes for a guide on profiling and an introduction to
 * multithreading (see also threads.c which is reference by the lab notes).
 */

/**
 * @brief Solve Poissons equation for a given cube with mixed boundary conditions.
 *
 * @param n             The edge length of the cube. n^3 number of elements.
 * @param source        Pointer to the source term cube, a.k.a. forcing function.
 * @param iterations    Number of iterations to perform.
 * @param threads       Number of threads to use for solving.
 * @param delta         Grid spacing.
 * @param debug         Set to true when operating in debug mode to enable verbose logging.
 * @return double*      Solution to Poissons equation.  Caller must free.
 */


 #define IDX(i,j,k,n) (k*(n*n) + j*(n) + i)     // This is 1 dim index mapping of the cube (for dynamic memory allocation)


 typedef struct {
    int id;
    int start;
    int end;
    int n;
    int iterations;
    float delta;
    int threads;
    double *source;
    double *curr;
    double *next;
} jacobi_worker_t;

// This updates part of the cube with the Jacobi relaxation rule
// and synchronises with other threads during each iteration.
void* jacobi_worker(void *arg) {
    jacobi_worker_t *thread_data = (jacobi_worker_t*) arg;
    int start = thread_data->start;     
    int end = thread_data->end;
    int n = thread_data->n;
    float delta = thread_data->delta;
    double *source = thread_data->source;
  
    for (int it = 0; it < thread_data->iterations; it++) {
        for (int i = start; i < end; i++) {
            if (i == 0 || i == n-1) continue;   // skip Dirichlet BCs

            for (int j = 0; j < n; j++) {
                for (int k = 0; k < n; k++) {

                    // Neumann BC handling
                    int j_top = (j == n-1)  ? (IDX(i,n,k,n)-IDX(i,n-2,k,n)) / (2 * delta) : j+1;
                    int j_bottom = (j == 0) ? (IDX(i,1,k,n)-IDX(i,-1,k,n)) / (2 * delta)  : j-1;
                    int k_top = (k == n-1)  ? (IDX(i,j,n,n)-IDX(i,j,n-2,n)) / (2 * delta) : k+1;
                    int k_bottom = (k == 0) ? (IDX(i,j,1,n)-IDX(i,j,-1,n)) / (2 * delta)  : k-1;

                    // This is the Jacobi update formula 
                    thread_data->next[IDX(i,j,k,n)] = (
                        thread_data->curr[IDX(i+1,j,k,n)] +
                        thread_data->curr[IDX(i-1,j,k,n)] +
                        thread_data->curr[IDX(i,j_top,k,n)] +
                        thread_data->curr[IDX(i,j_bottom,k,n)] +
                        thread_data->curr[IDX(i,j,k_top,n)] +
                        thread_data->curr[IDX(i,j,k_bottom,n)] -
                        delta*delta*source[IDX(i,j,k,n)]) / 6.0;
                }
            }
        }

        // Only thread 0 swaps the buffers
        if (thread_data->id == 0) {
            double *temp = thread_data->curr;
            thread_data->curr = thread_data->next;
            thread_data->next = temp;
        }

    }
    return NULL;
}


double* run_poisson(int n, double *source, int iterations, int threads, float delta, bool debug)
{
    if (debug)
    {
        printf ("Starting solver with:\n"
               "n = %i\n"
               "iterations = %i\n"
               "threads = %i\n"
               "delta = %f\n",
               n, iterations, threads, delta);
    }

    // Allocate some buffers to calculate the solution in
    double *curr = (double*)calloc (n * n * n, sizeof (double));
    double *next = (double*)calloc (n * n * n, sizeof (double));

    // Ensure we haven't run out of memory
    if (curr == NULL || next == NULL)
    {
        fprintf (stderr, "Error: ran out of memory when trying to allocate %i sized cube\n", n);
        exit (EXIT_FAILURE);
    }

    // TODO: solve Poisson's equation
    // Set Dirichlet boundary conditions on left and right sides
    for (int j = 0; j < n; j++) {
        for (int k = 0; k < n; k++) {
            curr[IDX(0, j, k, n)]     = -2.0;   // left side
            curr[IDX(n-1, j, k, n)]   =  1.0;   // right side
            next[IDX(0, j, k, n)]     = -2.0;
            next[IDX(n-1, j, k, n)]   =  1.0;
        }
    }
    
    range = (n * n * n);
    for (int t = 0; t < threads; t++) {
        thread_data[t].id = t;
        thread_data[t].start = (range * t) / threads;
        thread_data[t].end = (range * (t + 1)) / threads;
        thread_data[t].n = n;
        thread_data[t].iterations = iterations;
        thread_data[t].delta = delta;
        thread_data[t].threads = threads;
        thread_data[t].source = source;
        thread_data[t].curr = curr;
        thread_data[t].next = next;
        thread_data[t].barrier = &barrier;
        pthread_create(&thread_data[t].id, NULL, &jacobi_worker, &thread_data[t]);
    }

    // Wait for all threads to finish
    for (int t = 0; t < threads; t++) {
        pthread_join(&thread_data[t].id, NULL);
    }

    free (next);
    // Free one of the buffers and return the correct answer in the other. 
    // The caller is now responsible for free'ing the returned pointer.
    
    if (debug)
    {
        printf ("Finished solving.\n");
    }

    return curr;
}
