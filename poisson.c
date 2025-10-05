#include <stdbool.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

/**
* @brief a nicer indexing function helper 
*/
int in(int i, int j, int k, int n);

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
// This is new code

void* jacobi_worker(void *arg) {
    jacobi_worker_t *thread_data = (jacobi_worker_t*) arg;
    int start = thread_data->start;     
    int end = thread_data->end;
    int n = thread_data->n;
    float delta = thread_data->delta;
    double *source = thread_data->source;
  
    for (int it = 0; it < thread_data->iterations; it++) {
        for (int k = 0; k < n; k++) {
            for (int j = 0; j < n; j++) {
                for (int i = 1; i < n-1; i++) {  
                    if (i == 0 || i == n-1) continue;   // skip Dirichlet BCs
                    
                    // check for the neumann boundary conditions
                    int j_m = j == 0    ? 1     : j - 1;
                    int j_p = j == n-1  ? n - 2 : j + 1; 
                    int k_m = k == 0    ? 1     : k - 1;
                    int k_p = k == n-1  ? n -2  : k + 1;
                    
                    // calculate the poisson equation for each 
                    next[in(i,j,k,n)] =
                    (curr[in(i+1,j,k,n)] + 
                     curr[in(i-1,j,k,n)] + 
                     curr[in(i,j_p,k,n)] + 
                     curr[in(i,j_m,k,n)] +
                     curr[in(i,j,k_m,n)] + 
                     curr[in(i,j,k_p,n)] -
                     delta * delta * source[in(i,j,k,n)]) / 6.0;
                }
            }      
        } 
    }

    // Swap over current and next arrays
    if (thread_data->id == 0) {
        double *temp = thread_data->curr;
        thread_data->curr = thread_data->next;
        thread_data->next = temp;
    }

    return NULL
}


// End of new code

 double* run_poisson (int n, double *source, int iterations, int threads, float delta, bool debug)
{
    
    clock_t start = clock();    // Record the start clock tick

    pthread_t num_threads[threads];
    jacobi_worker_t *thread_data;

    if (debug)
    {   
        // Debugging info
        printf ("Starting solver with:\n"
               "n = %i\n"
               "iterations = %i\n"
               "threads = %i\n"
               "delta = %f\n",
               n, iterations, threads, delta);
        printf ("\n");
        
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

    // Set Dirichlet boundary conditions on left and right sides
    for (int j = 0; j < n; j++) {
        for (int k = 0; k < n; k++) {
            curr[(k * n + j) * n + 0     ]   = -2.0;    // x = 0 face
            curr[(k * n + j) * n + (n-1) ]   = 1.0;     // x = n face
            next[(k * n + j) * n + 0     ]   = -2.0;    // x = 0 face
            next [(k * n + j) * n + (n-1)]   = 1.0;     // x = n face
        }
    }

    for (int t = 0; t < threads; t++) {
        thread_data[t].id = t;
        thread_data[t].start = (n * n * n * t) / threads;
        thread_data[t].end = (n * n * n * (t + 1)) / threads;
        thread_data[t].n = n;
        thread_data[t].iterations = iterations;
        thread_data[t].delta = delta;
        thread_data[t].threads = threads;
        thread_data[t].source = source;
        thread_data[t].curr = curr;
        thread_data[t].next = next;

        pthread_create(&num_threads[t], NULL, &jacobi_worker, &thread_data[t]);
        pthread_join(num_threads[t], NULL);
    }


    // Free one of the buffers and return the correct answer in the other.
    // The caller is now responsible for free'ing the returned pointer.
    free (next);
    clock_t end = clock();
    double time_taken = (double)(end - start) / (CLOCKS_PER_SEC);

    if (debug)
    {   

        printf ("Finished solving.\n");
        printf ("Time taken by program is : %f seconds\n \n", time_taken);
    }

    return curr;
}

int in(int i, int j, int k, int n) {
    return ((k * n + j) * n + i);
}