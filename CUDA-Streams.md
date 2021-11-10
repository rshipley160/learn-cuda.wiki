[Previous: Intro to Asynchronous Computing](https://github.com/rshipley160/learn-cuda/wiki/Intro-to-Asynchronous-Computing)

In the last article, we went over the basic concept of asynchronous computing, most importantly that it frees up the CPU to perform other tasks while our GPU kernel is running.  

In this article, we're going to take advantage of asynchronous processing to fill some arrays on both the GPU and CPU, and observe the performance increase we get from doing so compared to performing the same task synchronously.

## Problem Setup

First let's define the synchronous algorithm for our array filling function. Not only with this give us a baseline to compare the performance of the asynchronous method to, it also gives as a foundation to work from when we start looking at how to make a method asynchronous.
In essence, what we want is a function that will fill two arrays, one on the host side and one on the device side, with a specified value.

On the GPU side, we can use a simple kernel that has each thread set an element of the array based on its unique ID.
```cuda
// Fill an array with a given value
__global__ void array_fill_1D(int *array, int arraySize, int value) {
    int id = blockDim.x * blockIdx.x + threadIdx.x;

    // Protect against accesses outside of array bounds
    if (id < arraySize)
        array[id] = value;
}
```
From there, we are ready to create the synchronous version of the CPU/GPU fill function, which I've named `twinArrayFill` because it fills two arrays that reside on two different devices but are otherwise identical.

```cuda
void sync_twinArrayFill(int *h_array, int * d_array, int arraySize, int value) {
    const int BLOCK_SIZE = 512;

    // Determine how many 512-thread blocks are needed to fill the array
    int gridSize = arraySize / BLOCK_SIZE;
    // Add an extra block if arraySize isn't evenly divisible by BLOCK_SIZE
    gridSize += (arraySize % BLOCK_SIZE) ? 1 : 0;

    array_fill_1D<<<gridSize, BLOCK_SIZE>>>(d_array, arraySize, value);

    for (int i=0; i<arraySize; i++)
        h_array[i] = value;
}
```

So as you can see, all we are doing is determining what the appropriate size of the kernel is (based on the size of the array), running the GPU array fill kernel, and then iterating through the CPU array to fill it at the end.  

Now let's do the same thing asynchronously!

## Asynchronous Execution Using Streams

Now we have the basic function that we want to make asynchronous, but how do we actually go about making sure that the GPU kernel actually runs asynchronously?  

The answer to this lies in _streams_. In CUDA nomenclature, _streams_ refer to individual lines of execution that each accomplish a sequential set of tasks independently of one another. By separating tasks into separate streams, we allow them to happen concurrently, which is how we enable our programs to become asynchronous. If one or more of our tasks __do__ depend on other tasks, we can put those tasks in the same stream, because all of the tasks in any individual stream are still executed sequentially.  

For this reason, a program is not asynchronous just because it uses a stream. In fact, we have already demonstrated this in all of our prior programs: though you likely did not know it at the time, all of those programs were running in stream 0, CUDA's _default stream_. Unless explicitly specified, all host and device operations in a CUDA program run on stream 0, which causes them to be executed sequentially. To take advantage of the asynchronous execution CUDA offers, we need to create a new stream to run our asynchronous tasks in.  

Let's do this right at the top of our `async_twinArrayFill` function:

```cuda
void async_twinArrayFill(int *h_array, int * d_array, int arraySize, int value) {
    cudaStream_t stream;
    cudaStreamCreate(&stream);
```

These two lines are the first steps to using streams in any CUDA program. First, a stream must be declared as type `cudaStream_t`, and then, before it can be used, it must be initialized using `cudaStreamCreate`. Failing to initialize a stream before attempting to run a task on it will likely cause your program to crash.

With our stream initialized, we can make two other minor modifications in order to get our asynchronous function up and running.  
In our kernel launch, we add two more parameters within the triple angled brackets:
```cuda
array_fill_1D<<<gridSize, BLOCK_SIZE, 0, stream>>>(d_array, arraySize, value);
```

The third value, 0, sets the amount of shared memory we would like the kernel to use. Since our array fill kernel does not use shared memory, we can set this to 0.

The fourth value is where we can specify the stream that we want the kernel to run on. By default, its value is 0 as a signal that it should run on the default execution stream, but you can designate the kernel to run on any other stream you have created simply by passing the intended stream as the fourth parameter to the kernel configuration.

One other change we have to make is the addition of a call to `cudaStreamSynchronize` right before the end of the function:
```cuda
cudaStreamSynchronize(stream);
```
By issuing a call to synchronize with another stream, we can cause one stream (the __waiting stream__; the stream calling the cudaStreamSynchronize function) to wait on another stream (the __active stream__ passed as a parameter to cudaStreamSynchronize) to complete. This form of synchronization causes the waiting stream to delay execution of all of its other tasks until all of the tasks currently dispatched to the active stream have been completed.  

In this case, we want the default stream to wait on our new stream to complete because we want to ensure that both the CPU and GPU arrays are filled before allowing the function to return. It is also very important to note that the call to synchronize the streams is placed _after_ the lines of CPU coed we want to process asynchronously. Synchronizing the GPU stream before filling the CPU array would negate our efforts to run them asynchronously, since the CPU would still be waiting on the GPU to complete before beginning to fill the host-side array.

At the very end of our asynchronous function, we need to add one more API call. This time, we are going to be deallocating our stream:
```cuda
cudaStreamDestroy(stream);
```
Just as you allocate and deallocate memory using `malloc` and `free`, so too are streams allocated via `cudaStreamCreate` and `cudaStreamDestroy`. Your programs will run without deallocating streams just as they will without deallocating memory, but that does not make it any less important to do so in either case.  

Adding these four changes (stream creation & initialization, modified kernel configuration, stream synchronization, and stream deallocation), we have successfully converted our synchronous twinArrayFill into an asynchronous function which can fill GPU and CPU arrays at the same time.

```cuda
void async_twinArrayFill(int *h_array, int * d_array, int arraySize, int value) {
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    const int BLOCK_SIZE = 512;

    // Determine how many 512-thread blocks are needed to fill the array
    int gridSize = arraySize / BLOCK_SIZE;
    // Add an extra block if arraySize isn't evenly divisible by BLOCK_SIZE
    gridSize += (arraySize % BLOCK_SIZE) ? 1 : 0;

    array_fill_1D<<<gridSize, BLOCK_SIZE, 0, stream>>>(d_array, arraySize, value);

    for (int i=0; i<arraySize; i++)
        h_array[i] = value;

    cudaStreamSynchronize(stream);

    cudaStreamDestroy(stream);
}
```

## Timing GPU Functions Using Events

One thing that would be nice to have for our synchronous-asynchronous experiment is the completion time of each function, so that we have a more accurate notion of how much the overall performance has changed between the two algorithms.  
While C does have timing functions, they work with respect to the CPU, not the GPU, which can cause them to give inaccurate readings for GPU events.  

Instead, we are going to use CUDA's Event objects to record the time it takes for both our synchronous and asynchronous functions to complete.

Events can be used in a few different contexts, which we will explore further on in this series, but in all of them they are used as markers for specific points in time where something interesting has happened. In addition to marking a specific point in time, each event can also be tied to a specific stream, which can be used to allow each stream to more easily sort through which events it cares about, and which ones it does not.  

Here we are going to be using events solely to time the beginning and end of our twinArrayFill functions. We can then calculate the amount of time that elapses between those two event markers to determine how long each function takes.

To see how events work, let's add them to the `async_twinArrayFill` function we just completed:

```cuda
float async_twinArrayFill(int *h_array, int * d_array, int arraySize, int value) {
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    cudaEvent_t clockStart, clockStop;
    cudaEventCreate(&clockStart);
    cudaEventCreate(&clockStop);

    const int BLOCK_SIZE = 512;

    // Determine how many 512-thread blocks are needed to fill the array
    int gridSize = arraySize / BLOCK_SIZE;
    // Add an extra block if arraySize isn't evenly divisible by BLOCK_SIZE
    gridSize += (arraySize % BLOCK_SIZE) ? 1 : 0;

    cudaEventRecord(clockStart, 0);

        array_fill_1D<<<gridSize, BLOCK_SIZE, 0, stream>>>(d_array, arraySize, value);

        for (int i=0; i<arraySize; i++)
            h_array[i] = value;

        cudaStreamSynchronize(stream);

    cudaEventRecord(clockStop, 0);

    cudaEventSynchronize(clockStop);
    
    float timeElapsed;
    cudaEventElapsedTime(&timeElapsed, clockStart, clockStop);

    cudaEventDestroy(clockStart);
    cudaEventDestroy(clockStop);

    cudaStreamDestroy(stream);

    return timeElapsed;
}
```

As with streams, the first thing we have to do is declare our `cudaEvent_t` objects and initialize them with `cudaEventCreate` to actually allocate an object to use any time we reference our events. In this case our events are named clockStart and clockStop because we will be using them to signal when we want to start and stop the timer for our memory transfers.

```cuda
    cudaEvent_t clockStart, clockStop;
    cudaEventCreate(&clockStart);
    cudaEventCreate(&clockStop);
``` 

Next we mark the point in the execution of the stream that we want each event to be recorded as well as the stream we want each to be recorded under. In this case, we pass 0 as the second parameter to cudaEventRecord because we want both of the events to be recorded at points during the execution of the default stream.  
If we wanted the events to be recorded in a different stream, we would pass that stream as the second parameter to the record function instead of 0.

```cuda
    cudaEventRecord(clockStart, 0);

        array_fill_1D<<<gridSize, BLOCK_SIZE, 0, stream>>>(d_array, arraySize, value);

        for (int i=0; i<arraySize; i++)
            h_array[i] = value;

        cudaStreamSynchronize(stream);

    cudaEventRecord(clockStop, 0);
```

It's important to note that the recording of clockStop happens after both streams have been synchronized. This forces us to wait until both of the streams have finished processing. If we were to instead record clockStop in stream `stream` before the synchronization, it is likely that the time we record would be faster than the true time it takes to perform both copies, since the only operation we can be sure has completed is the array fill kernel and not the for loop on the CPU. Similarly, recording clockStop on stream 0 before the synchronization would only ensure that the CPU code has completed and may record the ending time before the kernel has completed. Only recording on stream 0 after both streams have been synchronized ensures that the time it takes for both events to complete has been accounted for.

```cuda
    cudaEventSynchronize(clockStop);

    float timeElapsed;
    cudaEventElapsedTime(&timeElapsed, clockStart, clockStop);

    cudaEventDestroy(clockStart);
    cudaEventDestroy(clockStop);
```

Just after we record clockStop, we also synchronize with the clockStop event. This is to ensure that the everything preceding the event has occurred before continuing on. Due to the asynchronous nature of this function, we risk attempting to get the time that has elapsed between our events before the stop event has been recorded if we do not take this precaution. 

We can determine how much time has gone by between our two events (and thus how long our combined array fills have taken) using the cudaEventElapsedTime function. Because this function is GPU-reliant, it can't pass back values like normal CPU functions can, which is why we have to declare the float timeElapsed and pass a pointer to it along with both of our events in order to get our completion time.

After we are done using our events to get the amount of time elapsed, we can then deallocate them just as we did with the stream objects, and then return the timeElapsed from the function so that we can use it in our driver code. Don't forget to change the function type to `float` when you add the return statement!

With that, all the heavy lifting is done. We can apply the exact same set of changes to the synchronous version of the function, and voil&agrave;! Both functions now return the amount of time they take for asynchronous and synchronous twin array fills, respectively.

We can use some fairly minimal driver code to initialize somewhat large arrays to pass to each function and then print the times for each:
```cuda
int main(int argc, char *argv[]) {

    const int NUM_ELEMENTS = 1048576;

    int *h_array = (int *) malloc(sizeof(int)*NUM_ELEMENTS);
    
    int *d_array;
    cudaMalloc(&d_array, sizeof(int) * NUM_ELEMENTS);

    float sync_time = sync_twinArrayFill(h_array, d_array, NUM_ELEMENTS, 16);
    printf("Synchronous completion time: %f\n", sync_time);
    
    float async_time = async_twinArrayFill(h_array, d_array, NUM_ELEMENTS, 16);
    printf("Asynchronous completion time: %f\n", async_time);

    free(h_array);
    cudaFree(d_array);
}
```

In my execution environment, the overall completion times are fairly small, but the difference between synchronous and asynchronous execution is apparent:
```
Synchronous completion time: 4.624384
Asynchronous completion time: 4.051968
```
If you divide the asynchronous time by the synchronous time, you can see that the asynchronous version takes ~88% of the time that the synchronous version does, which is quite a significant improvement given the ease with which it can be implemented.

If you want to take a look at the full program for our synchronous vs asynchronous example, you can check it out [here](https://github.com/rshipley160/learn-cuda/blob/main/CUDA%20Streams/cuda-streams.cu). Otherwise, you are ready to move on to the next article on asynchronous memory transfers.

[Next: Asynchronous Memory Transfers]()