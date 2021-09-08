## Overview
There are sometimes occasions in which a CPU task needs to be performed during the course of executing a set of streams or a graph, which may initially seem problematic because stream and graph execution are intrinsically asynchronous from the CPU's point of view, but by the end of this article we will have implemented the following methods for launching CPU functions in-between GPU kernels:
1. Stream Synchronization
2. Using Host Functions within CUDA Streams
3. Host Nodes for CUDA Graphs

## Setup
To illustrate these three methods of scheduling CPU tasks, we are going to implement multiple versions of a program which uses both host and device functions in order to come up with a list of all prime numbers less than a given value. This prime number algorithm has three basic steps:
1. Run a kernel for each prime number between 2 and 10 (2, 3, 5, and 7) that simply stores the modulus of each thread's rank (0-511) into an array.
2. Run another set of kernels that calculates the element-wise AND of these modulo-remainder arrays
3. Run a host function that scans through the final array for non-zero elements and records them.  

We then repeat steps 1-3 using the list of prime numbers obtained in order to validate that they are actually prime. 121, for example, would be flagged as prime on the first pass since 11 is excluded from the list of factors checked on that pass, but would be caught the second time because 11 will have been added to the list of prime numbers by step 3.  

The reason this method works to find prime numbers is because prime numbers have the special property that they are not evenly divisible by anything other than themselves and 1. Every other number will be divisible by one or more prime numbers, meaning that their corresponding element in the array resulting from step 2 will hold a value of 0. From there, we AND together the modulo-remainder arrays element by element, resulting in a 1 for any index that has no 0s in any of the remainder arrays, and 0 if the index was evenly divisible by any of the initial prime numbers. After that, it becomes a simple matter of determining which numbers in the array are non-zero and gathering them together.
  
From these definitions, we can formulate our three essential functions
```cuda
#include <stdio.h>

// Step 1
/*
    Fills the remainders array with the results of n % divisor for n from 0 to maxDividend - 1
    Assumes a 1-dimensional block and grid configuration
*/
__global__ void knModulo(int divisor, int *remainders, int maxDividend) {
    // The unique rank of each thread
    int rank = blockIdx.x * blockDim.x + threadIdx.x;

    // Thread guard to prevent illegal memory accesses
    if (rank > maxDividend)
        return;

    // If a rank is equal to the prime divisor, we don't want a value of 0 to be stored
    // because that would indicate that the rank is not prime when it actually is
    if (rank == divisor) {
        // Thus we make sure to store a nonzero value
        remainders[rank] = 1;
    }
    // We do not want to count 1 as a prime - if we do, the second pass won't register any prime numbers
    else if (rank == 1)
        remainders[rank] = 0;

    else
        remainders[rank] = rank % divisor;
}


// Step 2
// Calculates element-wise AND of two arrays and stores results in dstArray
__global__ void knArrayAnd(int *dstArray, int *otherArray, int size) {
    // The unique rank of each thread
    int rank = blockIdx.x * blockDim.x + threadIdx.x;

    // Thread guard to prevent illegal memory accesses
    if (rank > size)
        return;

    dstArray[rank] = dstArray[rank] && otherArray[rank];
}


// Step 3
/*
    Stores all of the indices of non-zero elements in srcArray in destArray
    Returns the number of non-zero elements found
    destArray must be the same size as srcArray - could result in index out of bounds otherwise
*/
int getNonZeroElements(int *srcArray, int srcSize, int *destArray) {
    int destSize = 0;
    for(int srcIndex = 0; srcIndex < srcSize; srcIndex++)
    {
        if (srcArray[srcIndex] != 0)
        {
            destArray[destSize] = srcIndex;
            destSize = destSize + 1;
        }
    }
    return destSize;
}
```
With these three functions defined, we can now move on to implementing our prime-finder programs and learning about the different options for launching CPU functions during GPU kernel execution

## Stream-wide Synchronization
The simplest way to synchronize stream and host execution is to explicitly synchronize the stream(s) that the host function should allow to complete before it runs. In abstract, it looks something like this:
```cuda
kernelFunc<<<numBlocks, numThreads, 0, stream>>>();

// Make host execution stream wait until stream processing is complete
cudaStreamSynchronize(stream);

hostFunc();

kernelFuncTwo<<<numBlocks, numThreads, 0, stream>>>();
```
You should take away two things from this pseudocode example: 
1. We are using the `cudaStreamSynchronize` function covered in earlier tutorials to delay execution of the host stream. Unlike events, using this method will cause the host stream to wait until the _entire_ stream has finished processing, meaning that all kernels launched prior to that point will complete before the host function can run.
2. There is no synchronization method between the host function call and the second kernel launch. This is because the host function and the kernel launch for the second kernel both take place on the host execution stream and therefore are completed sequentially. Once the second kernel is launched, the GPU is once again running asynchronously to the CPU.  

With that in mind, let's start writing our prime-finder program, step by step.  
First we'll get the boring stuff out of the way: declaring our variables, allocating memory, and creating/initializing stream objects:
```cuda
int main(int argc, char *argv[]) {
    // The number of threads to launch our kernel with
    // Also the upper bound of our primes search
    const int NUM_THREADS = 512;

    // Our initial list of prime numbers < 10
    int numPrimes = 4;
    int h_primes[numPrimes] = {2, 3, 5, 7};

    // Allocate device memory for modulo operation remainders for each of our initial prime numbers
    int **d_modulo_remainders;
    d_modulo_remainders = new int *[4];
    for (int i = 0; i < 4; i++)
        cudaMalloc(&(d_modulo_remainders[i]), sizeof(int)*NUM_THREADS);

    // Allocate host remainder array to hold results of dot product in step 2
    int *h_modulo_remainders = (int *) malloc(sizeof(int)*NUM_THREADS);

    // Create & initialize one stream for each of the initial primes
    cudaStream_t streams[4];
    for (int i = 0; i < 4; i++)
        cudaStreamCreate(&streams[i]);

```

Next we'll launch our modulo kernels, providing each one with the stream it will run on `streams[primeIndex]`, the prime number it will use as its divisor `h_primes[primeIndex]`, the remainders array it will fill `d_modulo_remainders[primeIndex]` and the maximum number of values to run the modulo operation on `NUM_THREADS`.

```cuda
    for (int primeIndex = 0; primeIndex < numPrimes; primeIndex++)
        knModulo<<<1, NUM_THREADS, 0, streams[primeIndex]>>>(h_primes[primeIndex], d_modulo_remainders[primeIndex], NUM_THREADS);
```

The next step is to launch the dot product module that will perform the element-wise multiplications of our modulo results. You might recognize this nested for-loop structure as the same template you would use for a sum-reduce operation, and that is because we are essentially doing the same thing, but in a slightly different context. Rather than sum all of the elements within a single array, here we are reducing by performing multiplication across multiple arrays using multiple kernels, which are run in separate streams so they can run in parallel. The overall structure of this reduction is very similar to the example covered in the [Practical Applications of Parallelism tutorial](WIP), so we won't get into the details of how this reduction pattern works in this article.  

The other thing to notice about this reduction is that we call `cudaStreamSynchronize` on both the source and destination streams before each call to the dot product kernel. This is because streams run asynchronously, both to the host stream and to one another, thus we must make sure that the processing from the previous iteration of the reduction is complete before continuing to avoid calculating the dot products out of order.

```cuda
    for (int step=1; step < numPrimes; step <<=1) {
        for (int streamIdx=0; streamIdx < numPrimes; streamIdx += step * 2) {
            int destStreamIdx = streamIdx;
            int srcStreamIdx  = streamIdx + step;
            if (srcStreamIdx < numPrimes) {
                // Make sure both streams have completed
                cudaStreamSynchronize(streams[destStreamIdx]);
                cudaStreamSynchronize(streams[srcStreamIdx]);
                
                // Run the element-wise AND kernel on the destination stream
                knArrayAnd<<<1, NUM_THREADS, 0, streams[destStreamIdx]>>>(d_modulo_remainders[destStreamIdx], d_modulo_remainders[srcStreamIdx], NUM_THREADS);
            }
        }
    }
```
Now we are ready to run our host function to search for all of the non-zero elements remaining after we have reduced all of our prime number searches down to one array. To run it, we call `cudaSynchronizeStream(streams[0])` to ensure that the dot product calculation has finished. We know to synchronize stream 0 because it is the stream that the final dot product result will be stored in, which must be up to date before we run the prime search function.  

After waiting for the stream to complete, we copy the results array back to the host, allocate a new integer pointer that will be used to store our list of prime numbers, as well as an integer to store the size of that list, and then call the `getNonZeroElements` function just as you would in a non-GPU program.

```cuda
    cudaStreamSynchronize(streams[0]);

    cudaMemcpy(h_modulo_remainders, d_modulo_remainders[0], sizeof(int)*NUM_THREADS, cudaMemcpyDeviceToHost);

    int *firstPassResults = (int *) malloc(sizeof(int)*NUM_THREADS);
    int numPrimes_new = getNonZeroElements(h_modulo_remainders, NUM_THREADS, firstPassResults);
```

And now we have our first list of primes! All that remains to wrap up our first pass is to copy our new list of primes to a new array (one that is `numPrimes_new` elements long rather than `NUM_THREADS` elements long) and dispose of all of the remaining first pass data structures that we won't be needing anymore.

```cuda
    // Create a clean array to hold our new list of primes
    int primes_new[numPrimes_new];
    memcpy(primes_new, firstPassResults, sizeof(int)*numPrimes_new);

    // Now we no longer need any first pass data structures
    free(firstPassResults);
    free(h_modulo_remainders);
    for (int i=0; i<4; i++) {
        cudaFree(d_modulo_remainders[i]);
        cudaStreamDestroy(streams[i]);
    }
```

With our first pass complete, we can now run the second pass the exact same way. Notice that we don't synchronize the streams after the host function executes - this is because it operates in the default stream, which is also responsible for kernel launch, thus the next set of kernels will only be launched after our host function completes. Here you can see the entire second pass of our prime finder program to get a better idea of all that we've covered in this tutorial. To keep things simple, we allocate all new variables (indicated by the suffixes `_new` and `_final`) to hold all of our second pass values.

```cuda
    //// Second pass - run the prime finder algorithm again to verify initial list
    // Allocate device memory for modulo operation remainders for each prime in the list
    int *d_modulo_remainders_new[numPrimes_new];
    for (int i = 0; i < numPrimes_new; i++)
        cudaMalloc(&(d_modulo_remainders_new[i]), sizeof(int)*NUM_THREADS);

    // Allocate host remainder array to hold results of dot product in step 2
    int *h_modulo_remainders_new = (int *) malloc(sizeof(int)*NUM_THREADS);

    // Create & initialize one stream for each of the initial primes
    cudaStream_t streams_new[numPrimes_new];
    for (int i = 0; i < numPrimes_new; i++)
        cudaStreamCreate(&(streams_new[i]));

    for (int primeIndex = 0; primeIndex < numPrimes_new; primeIndex++) {
        knModulo<<<1, NUM_THREADS, 0, streams_new[primeIndex]>>>(primes_new[primeIndex], d_modulo_remainders_new[primeIndex], NUM_THREADS);
    }

    for (int step=1; step < numPrimes_new; step <<=1) {
        for (int streamIdx=0; streamIdx < numPrimes_new; streamIdx += step * 2) {
            int destStreamIdx = streamIdx;
            int srcStreamIdx  = streamIdx + step;
            if (srcStreamIdx < numPrimes_new) {
                // Make sure both streams have completed
                cudaStreamSynchronize(streams_new[destStreamIdx]);
                cudaStreamSynchronize(streams_new[srcStreamIdx]);
                
                // Run the element-wise AND kernel on the destination stream
                knArrayAnd<<<1, NUM_THREADS, 0, streams_new[destStreamIdx]>>>(d_modulo_remainders_new[destStreamIdx], d_modulo_remainders_new[srcStreamIdx], NUM_THREADS);
            }
        }
    }

    cudaStreamSynchronize(streams_new[0]);

    cudaMemcpy(h_modulo_remainders_new, d_modulo_remainders_new[0], sizeof(int)*NUM_THREADS, cudaMemcpyDeviceToHost);

    int *secondPass_remainders = (int *) malloc(sizeof(int)*NUM_THREADS);
    int numPrimes_final = getNonZeroElements(h_modulo_remainders_new, NUM_THREADS, secondPass_remainders);

    int primes_final[numPrimes_final];
    memcpy(primes_final, secondPass_remainders, numPrimes_final);

    printf("\nThere are %d primes < %d:\n", numPrimes_final, NUM_THREADS);
    for (int i=0; i<numPrimes_final; i++)
        printf("%d ",secondPass_remainders[i]);
}
```

Congrats! You now know how to use host functions in conjunction with CUDA Streams. If you want to explore this code yourself, you can [download the example program here](https://github.com/rshipley160/learn-cuda/blob/main/Using%20Host%20Functions%20with%20Graphs%20&%20Streams/Stream-wide%20Synchronization.cu).

## Using Host Functions Within CUDA Streams

Stream synchronization can work well for tasks that are largely data parallel and require data to be consistent between the CPU and GPU, such as our example task of finding all of the prime numbers within a set range. For other tasks though, the explicit synchronization of one or more streams prior to host-side execution may become a costly overhead that can be overcome by enqueueing a host function to run on a CUDA device stream rather than the default execution stream.  
To accomplish this, CUDA has provided as single [cudaLaunchHostFunc](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXECUTION.html#group__CUDART__EXECUTION_1g05841eaa5f90f27124241baafb3e856f) function that enqueues a host function onto a stream along with the necessary parameters, which are wrapped up in the void pointer `userData`.
```cuda
__host__​ cudaError_t cudaLaunchHostFunc (cudaStream_t stream, cudaHostFn_t fn, void *userData)
```
To start understanding how this process works, let's begin by making the necessary modifications to our `gatherNonZeroElements` function defined at the top of the page. The documentation for the [cudaHostFn_t](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html#group__CUDART__TYPES_1g30104c99d85403b72b7c7ad72a4782fc) type shows something like this:
```cuda
void(CUDART_CB* cudaHostFn_t )( void*  userData )
```
In essence, this means that the `cudaHostFn_t` object represents a function with a `void` return type and a single parameter of type `void *`. This also tells us that we have to add the `CUDART_CB` pragma to our function to instruct the compiler that this function is a CUDA **R**un**T**ime **C**all**B**ack object.
