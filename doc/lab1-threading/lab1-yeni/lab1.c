#include <pthread.h>
#include <stdlib.h>
#include <stdio.h>
#include <unistd.h>

/**
 * lab1.c
 * 
 * This program uses multithreading, e.g., print out the numbers 1 through to 10, with each number on a different thread
 * 
 */

 #define NUM_THREADS     10


typedef struct
{
    int thread_id;      // Unique id of the worker thread
    int start;          // Start index of the worker thread
    int end;            // End index of the worker thread
} WorkerArgs;

void* worker (void* pargs)
{
    WorkerArgs* args = (WorkerArgs*)pargs;

    for (int i = args->start; i < args->end; i++)
    {
        // Print out some indentation
        for (int j = 0; j < args->thread_id; j++)
        {
            putchar ('\t');
        }
        printf ("%i\n", i);
        // Delay a random amount up to 1 second
        usleep (rand () % 1000000);
    }

    return NULL;
}

int main (int argc, char** argv)
{
    int range = 10;

    pthread_t threads[NUM_THREADS];
    WorkerArgs args[NUM_THREADS];

    // Launch each of the new worker threads
    for (int i = 1; i < NUM_THREADS + 1; i++)
    {
        // Fill in the arguments to the worker
        args[i].thread_id = i;
        args[i].start = i;
        args[i].end = i + 1;

        if (pthread_create (&threads[i], NULL, &worker, &args[i]) != 0)
        {
            fprintf (stderr, "Error creating worker thread!\n");
            return EXIT_FAILURE;
        }
    } 

    // Wait for all the threads to finish using join ()
    for (int i = 0; i < NUM_THREADS; i++)
    {
        pthread_join (threads[i], NULL);
    }


} 