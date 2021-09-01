There are sometimes occasions in which a CPU task needs to be performed during the course of a stream or graph's execution.  
The simplest way to accomplish this is to synchronize the stream(s) that need the CPU task to be performed before calling the host-side function, and then resuming the stream with the next kernel launch or memory operation. Assuming that `kernelTaskOne`, `kernelTaskTwo`, and `hostFunc` are already defined, the code below shows how to schedule a CPU process in between stream processes using synchronization.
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
You may notice that no synchronization or barrier is needed between the host function and the second kernel task. This is because all code running in the default stream (also called stream 0) is synchronous with respect to that stream