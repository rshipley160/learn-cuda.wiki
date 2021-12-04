[Previous: Intro to Asynchronous Computing](https://github.com/rshipley160/learn-cuda/wiki/Intro-to-Asynchronous-Computing)

PLEASE READ: This article is a work in progress and is incomplete and somewhat incomprehensible at the moment. Proceed with caution!

In the last article, we went over the basic concept of asynchronous computing, most importantly that it allows the GPU to perform multiple tasks in parallel with one another.

In this article, we're going to take advantage of asynchronous processing to perform multiple matrix multiplication operations in parallel and observe the speedup we get from doing so.

## Problem Setup

For this problem, we will use the same matrix multiplication kernel introduced in the [matrix multiplication tutorial](https://github.com/rshipley160/learn-cuda/wiki/Matrix-Multiplication). In case you didn't read that tutorial or need a refresher, here are the basics of the algorithm we're going to be using:  
- The kernel is launched using 2D blocks and grids  
- Each thread corresponds to a single element in the output matrix  
- The x and y index of each thread are used to the row and column of the output  
- That in turn determine the input values to use  
- Each thread computes and stores the dot product of each individual row/column combination  

## Synchronous Execution

Because the purpose of this tutorial is to highlight the advantages that asynchronous execution can offer, in addition to how it can be achieved, our example is going to include two separate matrix multiplication problems, so our synchronous version will be very similar to the original matrix multiplication example, just with double the inputs and outputs and double the kernel launches.

We will also be adding in events like we have done before so that we can capture the amount of time the synchronous version of the function takes.  

Let's also wrap this whole thing up in a function that returns a `float` so that we can have an independent function that times itself and can return the time it takes, rather than trying to do all of that from the program driver directly.

```cuda 
float syncDoubleMatrix(int rows, int cols, int vectorLength) {

}
```

Inside of this function, we will first allocate two input matrices and an output matrix for each multiplication problem.

```cuda 
float syncDoubleMatrix(int rows, int cols, int vectorLength) {
    float *A, *B, *C; // A and B are inputs, C is output
    cudaMalloc(&A, sizeof(float)*rows*vectorLength);
    cudaMalloc(&B, sizeof(float)*cols*vectorLength);
    cudaMalloc(&C, sizeof(float)*rows*cols);

    float *A2, *B2, *C2; // A2 and B2 are inputs, C2 is output
    cudaMalloc(&A2, sizeof(float)*rows*vectorLength);
    cudaMalloc(&B2, sizeof(float)*cols*vectorLength);
    cudaMalloc(&C2, sizeof(float)*rows*cols);
```
Then we simply fill the input matrices and launch our two kernels as normal. Well, almost. In this case, because we are wanting to compare timing, we want to run the process two times: once before timing to prevent cold-start issues from affecting our output time, and once when we actually use the events to time the operation.  

```cuda
    // Fill input matrices with 1s
    matrix_fill<<<dim3(vectorLength / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM>>>(A, rows, vectorLength, 1);
    matrix_fill<<<dim3(cols/ BLOCK_LENGTH + 1, vectorLength / BLOCK_LENGTH + 1), BLOCK_DIM>>>(B, vectorLength, cols, 1);

    matrix_fill<<<dim3(vectorLength / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM>>>(A2, rows, vectorLength, 1);
    matrix_fill<<<dim3(cols/ BLOCK_LENGTH + 1, vectorLength / BLOCK_LENGTH + 1), BLOCK_DIM>>>(B2, vectorLength, cols, 1);

    // Do a dry run to warm up the GPU
    matrix_mul<<<dim3(cols / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM>>>(A, B, C, rows, cols, vectorLength);
    matrix_mul<<<dim3(cols / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM>>>(A2, B2, C2, rows, cols, vectorLength);

    // Start the timer and do it for real    
    matrix_mul<<<dim3(cols / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM>>>(A2, B2, C2, rows, cols, vectorLength);
    matrix_mul<<<dim3(cols / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM>>>(A, B, C, rows, cols, vectorLength);

    cudaFree(A);
    cudaFree(B);
    cudaFree(C);

    cudaFree(A2);
    cudaFree(B2);
    cudaFree(C2);
}
```

By the way, BLOCK_LENGTH and BLOCK_DIM are macros set at the top of the program using
```cuda
#define BLOCK_LENGTH 8
#define BLOCK_DIM dim3(BLOCK_LENGTH, BLOCK_LENGTH)
```
This means we are using 8 x 8 blocks, or 64 threads per block.

## Asynchronous Execution Using Streams

So now we have the basic function that we want to make asynchronous, but how do we actually go about making sure that the second kernel runs parallel to the first?  

The answer to this lies in _streams_. In CUDA nomenclature, _streams_ refer to individual lines of execution that each accomplish a sequential set of tasks independently of one another. By separating tasks into separate streams, we allow them to happen concurrently, which is how we enable our programs to become asynchronous. If one or more of our tasks __do__ depend on other tasks, we can put those tasks in the same stream, because all of the tasks in any individual stream are still executed sequentially.  

For this reason, a program is not asynchronous just because it uses a stream. In fact, we have already demonstrated this in all of our prior programs: though you likely did not know it at the time, all of those programs were running in stream 0, CUDA's _default stream_. Unless explicitly specified, all GPU operations in a CUDA program run on stream 0, which causes them to be executed sequentially. To take advantage of the asynchronous execution CUDA offers, we need to create a new stream to run our asynchronous tasks in.  

Let's start by copying the contents of our `syncDoubleMatrix` function into a new `asyncDoubleMatrix` function:

```cuda
float asyncDoubleMatrix(int rows, int cols, int vectorLength) {
    float *A, *B, *C; // A and B are inputs, C is output
    cudaMalloc(&A, sizeof(float)*rows*vectorLength);
    cudaMalloc(&B, sizeof(float)*cols*vectorLength);
    cudaMalloc(&C, sizeof(float)*rows*cols);

    float *A2, *B2, *C2; // A2 and B2 are inputs, C2 is output
    cudaMalloc(&A2, sizeof(float)*rows*vectorLength);
    cudaMalloc(&B2, sizeof(float)*cols*vectorLength);
    cudaMalloc(&C2, sizeof(float)*rows*cols);

    // Fill input matrices with 1s
    matrix_fill<<<dim3(vectorLength / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM>>>(A, rows, vectorLength, 1);
    matrix_fill<<<dim3(cols/ BLOCK_LENGTH + 1, vectorLength / BLOCK_LENGTH + 1), BLOCK_DIM>>>(B, vectorLength, cols, 1);

    matrix_fill<<<dim3(vectorLength / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM>>>(A2, rows, vectorLength, 1);
    matrix_fill<<<dim3(cols/ BLOCK_LENGTH + 1, vectorLength / BLOCK_LENGTH + 1), BLOCK_DIM>>>(B2, vectorLength, cols, 1);

    // Do a dry run to warm up the GPU
    matrix_mul<<<dim3(cols / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM>>>(A, B, C, rows, cols, vectorLength);
    matrix_mul<<<dim3(cols / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM>>>(A2, B2, C2, rows, cols, vectorLength);

    // Start the timer and do it for real    
    matrix_mul<<<dim3(cols / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM>>>(A2, B2, C2, rows, cols, vectorLength);
    matrix_mul<<<dim3(cols / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM>>>(A, B, C, rows, cols, vectorLength);

    cudaFree(A);
    cudaFree(B);
    cudaFree(C);

    cudaFree(A2);
    cudaFree(B2);
    cudaFree(C2);
}
```

### Creating Streams

Now all we have to do is create a second stream for the second kernel to run on, and then tell it to actually run on that stream. We also have to do some cleanup afterwards but we'll get to that later.

```cuda
    cudaStream_t secondStream;
    cudaStreamCreate(&secondStream);
```

These two lines are the first steps to using streams in any CUDA program. Before a stream is valid, it must be declared as type `cudaStream_t` and then it must be initialized using a stream allocation function, in this case `cudaStreamCreate`. Failing to initialize a stream before attempting to run a task on it will likely cause your program to crash.

### Launching Kernels On Streams

With our stream initialized, we can make two other minor modifications in order to get our asynchronous function up and running.  
In both launches of our secondary multiplication kernel, we need add two more parameters within the triple angled brackets:
```cuda
matrix_mul<<<dim3(cols / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), 0, secondStream>>>(A2, B2, C2, rows, cols, vector_length);
```

The third value, 0, sets the amount of shared memory we would like the kernel to use, in bytes. Since our array fill kernel does not use shared memory, we can set this to 0.

The fourth value is where we can specify the stream that we want the kernel to run on. By default, every kernel runs on stream 0, but you can designate the kernel to run on any other stream you have created simply by passing the intended stream as the fourth parameter to the kernel configuration, in this case `secondStream`.

### Stream Cleanup 

One other change we have to make is the addition of a call to `cudaStreamSynchronize`:
```cuda
// Wait for streams 
cudaStreamSynchronize(secondStream);
```
By issuing a call to synchronize with another stream, we can cause the default stream to wait on another stream of our choice (the stream passed as a parameter to cudaStreamSynchronize) to complete its current line of tasks before it can continue. In this case we want to synchronize `secondStream` with stream 0 because we need to ensure that all of its tasks are complete before stopping the timer, which is done in the default stream.

It should be noted that this method can only be used to synchronize a stream with the default stream; there is no way to explicitly synchronize two GPU streams using the stream synchronize function. If stream synchronization is to be done using the `cudaStreamSynchronize` function, both streams must be synchronized with the default stream before continuing. Soon we will cover methods that are more efficient than stream synchronization which do allow for direct stream-to-stream synchronization.

Synchronizations can cause very large delays if you are not careful, so you should try to use them as little as possible and to wait until the last viable moment to do so when necessary.

Finally, at the very end of our asynchronous function, we need to add one more API call. This time, we are going to be deallocating our stream:
```cuda
cudaStreamDestroy(secondStream);
```
Just as you allocate and deallocate memory using `malloc` and `free`, so too are streams allocated via `cudaStreamCreate` and `cudaStreamDestroy`. Your programs will run without deallocating streams just as they will without deallocating memory, but that does not make it any less important to do so in either case.  

Adding these four changes (stream creation & initialization, modified kernel configuration, stream synchronization, and stream deallocation), we have successfully converted our synchronous double matrix multiplier into an asynchronous one, which will hopefully be able to do the task twice as fast!

## Timing GPU Functions Using Events

While we have mentioned timing these two matrix multiplication functions to see how they perform against one another, we have not yet actually implemented any measures to do so. C and C++ do have timing functions, but they work with respect to the CPU, not the GPU, which can cause them to give inaccurate readings for GPU kernels.

Instead, we are going to use CUDA Events to record the time it takes for both our synchronous and asynchronous functions to complete.

Events can be used in a few different contexts, which we will explore further on in this series, but in all of them they are used as markers for specific points in time where something interesting has happened. In addition to marking a specific point in time, each event is also tied to a specific stream, meaning that they can be used to allow each stream to know when events it cares about have been completed.  

Here we are going to be using events solely to time the beginning and end of our matrix multiplication functions. After both of the events have been recorded, we can then calculate the amount of time that elapses between those two event markers to determine how long each function takes.

To see how events work, let's add them to the `asyncDoubleMatrix` function we just completed. The same changes can then be made to the sync function to have it return its completion time as well.

```cuda
float asyncDoubleMatrix(int rows, int cols, int vectorLength) {
    float *A, *B, *C; // A and B are inputs, C is output
    cudaMalloc(&A, sizeof(float)*rows*vectorLength);
    cudaMalloc(&B, sizeof(float)*cols*vectorLength);
    cudaMalloc(&C, sizeof(float)*rows*cols);

    float *A2, *B2, *C2; // A2 and B2 are inputs, C2 is output
    cudaMalloc(&A2, sizeof(float)*rows*vectorLength);
    cudaMalloc(&B2, sizeof(float)*cols*vectorLength);
    cudaMalloc(&C2, sizeof(float)*rows*cols);

    cudaStream_t secondStream;
    cudaStreamCreate(&secondStream);

    cudaEvent_t clockStart, clockStop;
    cudaEventCreate(&clockStart);
    cudaEventCreate(&clockStop);

    // Fill input matrices with 1s
    matrix_fill<<<dim3(vectorLength / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM>>>(A, rows, vectorLength, 1);
    matrix_fill<<<dim3(cols/ BLOCK_LENGTH + 1, vectorLength / BLOCK_LENGTH + 1), BLOCK_DIM>>>(B, vectorLength, cols, 1);

    matrix_fill<<<dim3(vectorLength / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM>>>(A2, rows, vectorLength, 1);
    matrix_fill<<<dim3(cols/ BLOCK_LENGTH + 1, vectorLength / BLOCK_LENGTH + 1), BLOCK_DIM>>>(B2, vectorLength, cols, 1);

    // Do a dry run to warm up the GPU
    matrix_mul<<<dim3(cols / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM>>>(A, B, C, rows, cols, vectorLength);
    matrix_mul<<<dim3(cols / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM, 0, secondStream>>>(A2, B2, C2, rows, cols, vectorLength);

    // Wait on previous async operations to complete before starting the timer
    cudaStreamSynchronize(secondStream);

    // Start the timer and do it for real    
    cudaEventRecord(clockStart);
    
        matrix_mul<<<dim3(cols / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM>>>(A, B, C, rows, cols, vectorLength);
        matrix_mul<<<dim3(cols / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM, 0, secondStream>>>(A2, B2, C2, rows, cols, vectorLength);
       
       // Wait on timed operations to complete before stopping the timer
       cudaStreamSynchronize(secondStream);

    cudaEventRecord(clockStop);
    cudaEventSynchronize(clockStop);

    float timeElapsed;
    cudaEventElapsedTime(&timeElapsed, clockStart, clockStop);

    cudaEventDestroy(clockStart);
    cudaEventDestroy(clockStop);

    cudaStreamDestroy(secondStream);

    cudaFree(A);
    cudaFree(B);
    cudaFree(C);

    cudaFree(A2);
    cudaFree(B2);
    cudaFree(C2);

    return timeElapsed;
}
```

### Creating Events

As with streams, the first thing we have to do is declare our `cudaEvent_t` objects and initialize them with `cudaEventCreate` to actually allocate an object to use any time we reference our events. In this case our events are named clockStart and clockStop because we will be using them to signal when we want to start and stop the timer for our memory transfers.

```cuda
    cudaEvent_t clockStart, clockStop;
    cudaEventCreate(&clockStart);
    cudaEventCreate(&clockStop);
``` 

### Recording Events

Next we mark the point in the execution of the stream that we want each event to be recorded as well as the stream we want each to be recorded under. In this case, we just pass the event name to the record function because we want it to be recorded in the default stream, but if we wanted the events to be recorded in a different stream, we would pass that stream as the second parameter to the record function.

```cuda
    cudaEventRecord(clockStart);
    
        matrix_mul<<<dim3(cols / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM>>>(A, B, C, rows, cols, vectorLength);
        matrix_mul<<<dim3(cols / BLOCK_LENGTH + 1, rows / BLOCK_LENGTH + 1), BLOCK_DIM, 0, secondStream>>>(A2, B2, C2, rows, cols, vectorLength);
       
       // Wait on timed operations to complete before stopping the timer
       cudaStreamSynchronize(secondStream);

    cudaEventRecord(clockStop);
```

It's important to note that the recording of clockStop happens after the second stream has been synchronized. This forces us to wait until both of the streams have finished processing. If we were to instead record clockStop in `secondStream` before the synchronization, it is likely that the time we record would be faster than the true time it takes to perform both matrix products, since the only operation we can be sure has completed is the multiplication on the stream. Similarly, recording clockStop on the default stream before the synchronization would only ensure that the task on the default stream has been completing. Only recording the event after the second stream has been synchronized with the recording stream ensures that both have completed before proceeding.

### Reading Time Between Events

```cuda
    cudaEventSynchronize(clockStop);

    float timeElapsed;
    cudaEventElapsedTime(&timeElapsed, clockStart, clockStop);

    cudaEventDestroy(clockStart);
    cudaEventDestroy(clockStop);
```

Just after we record clockStop, we also synchronize with the clockStop event. This is to ensure that the everything preceding the event (in the default stream) has occurred before continuing on. Due to the asynchronous nature of this function, we risk attempting to get the time that has elapsed between our events before the stop event has been recorded if we do not take this precaution. 

We can determine how much time has gone by between our two events (and thus how long our combined array fills have taken) using the cudaEventElapsedTime function. Because this function is GPU-reliant, it can't pass back values like normal CPU functions can, which is why we have to declare the float timeElapsed and pass a pointer to it along with both of our events in order to get our completion time.

After we are done using our events to get the amount of time elapsed, we can then deallocate them just as we did with the stream objects, and then return the timeElapsed from the function so that we can use it in our driver code. Don't forget to change the function type to `float` when you add the return statement!

With that, all the heavy lifting is done. We can apply the exact same set of changes to the synchronous version of the function, and voil&agrave;! Both functions now return the amount of time they take for asynchronous and synchronous twin array fills, respectively.

We can use some fairly minimal driver code to initialize somewhat large arrays to pass to each function and then print the times for each:
```cuda
int main(int argc, char *argv[]) {

    //Size of output matrix - # of rows in input A, # cols in B
    int ROWS = 64;
    int COLS = 64;

    // Other dimension of inputs - cols of A, rows of B
    const int VECTOR_LENGTH = 131072;

    float syncCompletionTime = syncDoubleMatrix(ROWS, COLS, VECTOR_LENGTH);

    printf("Synchronous completion time: %f\n", syncCompletionTime);

    float asyncCompletionTime = asyncDoubleMatrix(ROWS, COLS, VECTOR_LENGTH);

    printf("Asynchronous completion time: %f\n", asyncCompletionTime);

}
```

In my execution environment, this yields:
```
Synchronous completion time: 91.105278
Asynchronous completion time: 91.133949
```
Well that's disappointing! Why does it take the same amount of time for the asynchronous method to complete if its work is being done in parallel?

## Default Stream Characteristics

The answer lies in the fact that one of the streams we are using in the `asyncDoubleMatrix` function is stream 0, the default stream.  

While the default stream _is_ just another GPU stream, it also has some legacy characteristics that have carried over from previous CUDA versions, namely that the default stream will cause any other stream to _block_ (wait on something without performing work) on operations in the default stream instead of running in parallel to them.

There are two ways we can circumvent this behavior. The first is to create two streams for the asynchronous function to use, because the blocking behavior only applies to the default stream. If both of the kernels launched are __not__ on stream 0, then they will run asynchronously as we would expect.  

The other option, and the one we will use, is to modify the stream creation call to specify that we do not want it to block on the default stream. We can do this by simply replacing `cudaStreamCreate(&secondStream);` with
```cuda
cudaStreamCreateWithFlags(&secondStream, cudaStreamNonBlocking);
```
This allows our second stream to run in parallel with the default stream, meaning that the work now actually gets done in parallel instead of waiting until the default stream has finished before starting work on the second stream.

Now when we run it we get the values that we would expect:
```
Synchronous completion time: 91.149315
Asynchronous completion time: 45.762562
```

If you want to take a look at the full program for our synchronous vs asynchronous example, you can check it out [here](https://github.com/rshipley160/learn-cuda/blob/main/CUDA%20Streams/cuda-streams.cu). Otherwise, you are ready to move on to the next article on asynchronous memory transfers.

[Next: Asynchronous Memory Transfers](https://github.com/rshipley160/learn-cuda/wiki/Asynchronous-Memory-Transfers)