## Overview
There are sometimes occasions in which a CPU task needs to be performed during the course of executing a set of streams or a graph, which may initially seem problematic because stream and graph execution are intrinsically asynchronous from the CPU's point of view, but by the end of this article we will have implemented the following methods for launching CPU functions in-between GPU kernels:
1. Stream-wide Synchronization
2. Stream Callbacks
3. Host Nodes for CUDA Graphs

## Setup
To illustrate these three methods of scheduling CPU tasks, we are going to implement multiple versions of a program which uses both host and device functions in order to come up with a list of all prime numbers less than a given value. This prime number algorithm has three basic steps:
1. Run a kernel for each prime number between 2 and 10 (2, 3, 5, and 7) that simply stores the modulus of each thread's rank (0-511) into an array.
2. Run another set of kernels that calculates the element-wise product of these 4 arrays
3. Run a host function that scans through the final array for non-zero elements and records them.  

We then repeat steps 1-3 using the list of prime numbers obtained in order to validate that they are actually prime. 121, for example, would be flagged as prime on the first pass since 11 is excluded from the list of factors checked on that pass, but would be caught the second time because 11 will have been added to the list of prime numbers by step 3.  

The reason this method works to find prime numbers is because prime numbers have the special property that they are not evenly divisible by anything other than themselves and 1. Every other number will be divisible by one or more prime numbers, meaning that their corresponding element in the array resulting from step 2 will hold a value of 0. From there, it becomes a simple matter of determining which numbers in the array are non-zero and gathering them together.
  
From these definitions, we can formulate our three essential functions
```cuda
// Step 1
/*
    Fills the remainders array with the results of n % divisor for n from 0 to maxDividend - 1
    Assumes a 1-dimensional block and grid configuration
*/
__global__ void knModulo(int divisor, int *remainders, int maxDividend)
{
    // The unique rank of each thread
    int rank = blockIdx.x * blockDim.x + threadIdx.x;

    // Thread guard to prevent illegal memory accesses
    if (rank > maxDividend)
        return;

    // If a rank is equal to the prime divisor, we don't want a value of 0 to be stored
    // because that would indicate that the rank is not prime when it actually is
    if (rank == divisor)
        // Thus we make sure to store a nonzero value
        remainder[rank] == 1
    else
        remainder[rank] = rank % divisor;
}

// Step 2
// Calculates element-wise product of two arrays and stores results in dstArray
__global__ void knDotProduct(int *dstArray, int *otherArray)
{
    // The unique rank of each thread
    int rank = blockIdx.x * blockDim.x + threadIdx.x;

    // Thread guard to prevent illegal memory accesses
    if (rank > maxDividend)
        return;

    dstArray[rank] = dstArray[rank] * otherArray[rank];
}

// Step 3
/*
    Returns the indices of all non-zero elements in srcArray as elements of destArray in ascending order
    If the size of destArray is insufficient, all remaining elements will be discarded
    destSize will be overwritten with the number of elements in destArray
*/
void getNonZeroElements(int *srcArray, int srcSize, int *destArray, int *destSize)
{
    *destSize = 0;
    for(int srcIndex = 0; srcIndex < srcSize; srcIndex++)
    {
        if (srcArray[srcIndex] != 0)
        {
            destArray[*destSize] = srcIndex;
            *destSize = *destSize + 1;
        }
    }
}
```
In addition, we will also define a function that will allow us to gather our list of prime elements into a new array for our second pass:
```cuda
// Returns a newly allocated array of size numElements containing the elements found at the srcIndices in the srcArray
int* gatherElements(int *srcArray, int *srcIndices, int numElements)
{
    int *gatheredElements = (int *) malloc(sizeof(int)*numElements);
    for (int elemIndex = 0; elemIndex < numElements; elemIndex++)
    {
        gatheredElements[elemIndex] = srcArray[srcIndices[elemIndex]];
    }

    return gatheredElements;
}
```
With these four functions defined, we can now move on to implementing our prime-finder programs and learning about the different options for launching CPU functions during GPU kernel execution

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
// The number of threads to launch our kernel with
// Also the upper bound of our primes search
const int NUM_THREADS = 512;

// Our initial list of prime numbers < 10
int numPrimes = 4;
int h_primes[numPrimes] = {2, 3, 5, 7};

// Allocate device memory for modulo operation remainders for each of our initial prime numbers
int **d_modulo_remainders;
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

