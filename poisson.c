#include <stdbool.h>
#include <stdlib.h>
#include <stdio.h>
#include <pthread.h>
#include <time.h>
#include <immintrin.h>
/**
* @brief a nicer indexing function helper 
*/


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
    double delta;
    int threads;
    double *source;
    double *curr;
    double *next;
} jacobi_worker_t;

pthread_barrier_t barrier;

#define idx(i, j, k, n) (((k) * (n) + (j)) * (n) + (i)) // Make a look up table 

// static inline int idx(int i, int j, int k, int n) {
//     return ((k * n + j) * n + i);
// }

// This updates part of the cube with the Jacobi relaxation rule with its own thread. 
// Workers read 'curr' and write 'next'. After workers finish, the main thread swaps buffers

void* jacobi_worker(void *arg) {

    jacobi_worker_t *thread_data = (jacobi_worker_t*) arg;

    const int n = thread_data->n;
    const int start = thread_data->start;
    const int end = thread_data->end;
    const int iterations = thread_data->iterations;
    const double delta = thread_data->delta;
    const double delta2 = delta * delta;

    double *restrict curr   = thread_data->curr;
    double *restrict next   = thread_data->next;
    double *restrict source = thread_data->source;

    __m256d vec_six = _mm256_set1_pd(6.0);
    __m256d vec_delta2 = _mm256_set1_pd(delta2);
  
    for (int iter = 0; iter < iterations; iter++) {
        for (int k = 0; k < n; k++) {
            for (int j = 0; j < n; j++) {
                const int j_top    = (j == 0)     ? 1     : j - 1;
                const int j_bottom = (j == n - 1) ? n - 2 : j + 1;
                const int k_front  = (k == 0)     ? 1     : k - 1;
                const int k_back   = (k == n - 1) ? n - 2 : k + 1;

                int i = start;

                // Vectorise in chunks of 4
                for (; i + 3 < end; i += 4) {
                    if (i == 0 || i + 3 >= n - 1) {
                        break; 
                    }
                    // Load the vectors
                    __m256d vec_curr1 = _mm256_loadu_pd(&curr[idx(i + 1, j, k, n)]);
                    __m256d vec_curr2 = _mm256_loadu_pd(&curr[idx(i - 1, j, k, n)]);
                    __m256d vec_curr3 = _mm256_set1_pd(curr[idx(i, j_bottom, k, n)]);
                    __m256d vec_curr4 = _mm256_set1_pd(curr[idx(i, j_top, k, n)]);
                    __m256d vec_curr5 = _mm256_set1_pd(curr[idx(i, j, k_back, n)]);
                    __m256d vec_curr6 = _mm256_set1_pd(curr[idx(i, j, k_front, n)]);
                    __m256d src      = _mm256_loadu_pd(&source[idx(i, j, k, n)]);

                    // Sum the terms in the Poisson equation
                    __m256d sum = _mm256_add_pd(vec_curr1, vec_curr2);
                    sum = _mm256_add_pd(sum, vec_curr3);
                    sum = _mm256_add_pd(sum, vec_curr4);
                    sum = _mm256_add_pd(sum, vec_curr5);
                    sum = _mm256_add_pd(sum, vec_curr6);

                    // Compute result
                    __m256d tmp = _mm256_fnmadd_pd(vec_delta2, src, sum); // sum - delta²*src
                    __m256d result = _mm256_div_pd(tmp, vec_six);

                    _mm256_storeu_pd(&next[idx(i, j, k, n)], result);   // Store result in the 'next' buffer
                }

                // Remainder loop for leftover i elements
                for (; i < end; i++) {
                    if (i == 0 || i == n - 1) continue;

                    next[idx(i, j, k, n)] =
                        ( curr[idx(i+1, j, k, n)]
                        + curr[idx(i-1, j, k, n)]
                        + curr[idx(i, j_bottom, k, n)]
                        + curr[idx(i, j_top, k, n)]
                        + curr[idx(i, j, k_back, n)]
                        + curr[idx(i, j, k_front, n)]
                        - delta2 * source[idx(i, j, k, n)] ) / 6.0;
                }
            }
        }

        // Swap buffers
        double *tmp = curr;
        curr = next;
        next = tmp;

        pthread_barrier_wait(&barrier);
    }

    return NULL;
}

// Main thread creates 1 jacobi_worker_t struct per worker.
 double* run_poisson (int n, double *source, int iterations, int threads, float delta, bool debug)
{
    
    struct timespec overall_start, overall_end;
    double overall_elapsed;

    // Get start time
    clock_gettime(CLOCK_MONOTONIC, &overall_start);

    pthread_barrier_init(&barrier, NULL, threads);

    if ( !debug ) {
        // Debugging info
        printf("Starting solver with:\n"
               "n = %i\n"
               "iterations = %i\n"
               "threads = %i\n"
               "delta = %f\n",
               n, iterations, threads, delta);
        printf("\n");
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

    // Handle the Dirichlet BCs on left and right sides
    for (int j = 0; j < n; j++) {
        for (int k = 0; k < n; k++) {
            curr[idx(0, j, k, n)]   = -2.0;
            curr[idx(n-1, j, k, n)] =  1.0;
            next[idx(0, j, k, n)]   = -2.0;
            next[idx(n-1, j, k, n)] =  1.0;
        }
    }

    pthread_t *thread_id = malloc(sizeof(pthread_t) * threads);                 // This is to identify the specific running thread
    jacobi_worker_t *thread_data = malloc(sizeof(jacobi_worker_t) * threads);   // This allocates data per thread 

    // interior range (1 to n-2)
    int work_start = 1;
    int work_end   = n - 1;
    int work_count = work_end - work_start;


    // This is the main thread. it creates worker threads and assigns data to each worker.
    for (int t = 0; t < threads; t++) {
        int start_idx = work_start + (work_count * t) / threads;
        int end_idx   = work_start + (work_count * (t + 1)) / threads;

        thread_data[t].id = t;
        thread_data[t].start = start_idx;
        thread_data[t].end = end_idx;
        thread_data[t].n = n;
        thread_data[t].iterations = iterations;
        thread_data[t].delta = delta;
        thread_data[t].threads = threads;
        thread_data[t].source = source;
        thread_data[t].curr = curr;
        thread_data[t].next = next;
        // This creates a new worker thread with the new data
        pthread_create(&thread_id[t], NULL, jacobi_worker, &thread_data[t]);
    }
    for (int t = 0; t < threads; t++) {
        pthread_join(thread_id[t], NULL);
    }


    // Free one of the buffers and return the correct answer in the other.
    // The caller is now responsible for free'ing the returned pointer.
    free (next);
    free(thread_id);
    free(thread_data);

    // Get end time
    clock_gettime(CLOCK_MONOTONIC, &overall_end);

    overall_elapsed = (overall_end.tv_sec - overall_start.tv_sec) + 
                      (double)(overall_end.tv_nsec - overall_start.tv_nsec) / 1e9;

    if ( !debug ) {
        printf("Finished solving.\n");
        printf("Time taken by program is : %f seconds\n \n", overall_elapsed);
    }

    return curr;
}

