## Stream-wide synchronization
There are sometimes occasions in which a CPU task needs to be performed during the course of a stream or graph's execution.  
The simplest way to accomplish this is to synchronize the stream(s) that the host function should allow to complete before it runs. Assuming that `kernelTaskOne`, `kernelTaskTwo`, and `hostFunc` are already defined, the code below shows how to schedule a CPU process between stream processes using explicit synchronization.
```cuda
// Create and initialize stream object
cudaStream_t cudaStream;
cudaStreamCreate(&cudaStream);

// Launch task one on cudaStream with 1 block of 256 threads
kernelTaskOne<<<1, 256, 0, cudaStream>>>();

// Synchronize cudaStream so that we kernelTaskOne is complete
cudaStreamSynchronize(cudaStream);

// Launch host function
hostFunc();

// Execute next stream task
kernelTaskTwo<<<1, 256, 0, cudaStream>>>();
```
You may notice that no synchronization or barrier is needed between the host function and the second kernel task. This is because all code running in the default stream (also called stream 0) is synchronous with respect to that stream, including GPU-bound tasks like kernel launch.  
## Using CPU functions in a multi-stream environment
Using the same approach and function names as the previous segment, here is an example of how the same stream synchronization method can be applied in a multi-stream environment.  
```cuda
// Create and initialize both streams
cudaStream_t streamOne, streamTwo;
cudaStreamCreate(&streamOne);
cudaStreamCreate(&streamTwo);

// Launch task one on both streams with 1 block of 256 threads
kernelTaskOne<<<1, 256, 0, streamOne>>>();
kernelTaskOne<<<1, 256, 0, streamTwo>>>();

/* 
    Both instances of kernelTaskOne will now execute simultaneously
    We have no guarantees as to when each will complete
*/

// Synchronize both streams
cudaStreamSynchronize(streamOne);
cudaStreamSynchronize(streamTwo);

// Both streams have now completed their processing and the host task can begin
hostFunc();
```
Note that in this example, we assume that both instances of `kernelTaskOne` have to be complete before the CPU function can run, but we could just as easily remove one of the `cudaStreamSynchronize` calls if we only have to wait on a single stream. This would allow for the unsynchronized stream and the host function to run asynchronously with respect to one another, which could lead to a need for further synchronization in this program.