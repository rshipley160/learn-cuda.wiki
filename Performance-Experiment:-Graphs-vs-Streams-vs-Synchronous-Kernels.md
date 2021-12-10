In this experiment, we are going to benchmark the performance of synchronous kernels, streams, and graphs on our quadratic equation solver workflow (introduced [here](https://github.com/rshipley160/learn-cuda/wiki/Events-and-Dependencies)) to get an idea of how much performance we can gain from asynchronous workflows like graphs and streams relative to a fully synchronous GPU workflow. In the end we will be comparing performance of a stream-based workflow using events, since that was found to be the most efficient form of stream-based execution in an [earlier experiment](), a graph created using stream capture, a graph created explicitly, and a fully synchronous workflow as a control.

To do this, we will start by copying the graph-building code for each type of graph into two separate function, which each accept parameters specifying the memory locations to use and the size of the problem. The one below is copied almost line for line from the [explicit graph building tutorial]()

```cuda
cudaGraph_t buildQuadraticExpGraph(float * a, float *b, float *c, float *sol1, float *sol2, float *tmp, int numElements, int blockSize) {
    int gridSize = numElements / blockSize + 1;

    cudaGraph_t quadraticGraph;
    cudaGraphCreate(&quadraticGraph, 0);

    // Build the nodes that are part of the graph
    cudaGraphNode_t bSquaredNode;
    cudaKernelNodeParams bSquaredParams = {0};

    // ...

    //Complete graph and return
    cudaGraphAddKernelNode(&bMinusQuotientNode, quadraticGraph, nodeDependencies.data(), 1, &bMinusQuotientParams);

    return quadraticGraph;
}
```
In the stream capture version, we have to create and destroy the events used by the capture, but otherwise it is the same code as in the [stream capture tutorial]()
```cuda
cudaGraph_t buildQuadraticCapGraph(float * a, float *b, float *c, float *sol1, float *sol2, float *tmp, int numElements, int blockSize) {
    int gridSize = numElements / blockSize + 1;

    cudaStream_t bMinus;
    cudaStream_t bPlus;
    cudaStreamCreate(&bMinus);
    cudaStreamCreate(&bPlus);

    cudaEvent_t bPlusComplete;
    cudaEvent_t bMinusComplete;
    cudaEventCreate(&bPlusComplete);
    cudaEventCreate(&bMinusComplete);

    cudaGraph_t quadraticGraph;
    cudaGraphCreate(&quadraticGraph, 0);

    cudaStreamBeginCapture(bMinus, cudaStreamCaptureModeGlobal);
        // Fork into bPlus to make stream capture record bPlus activity
        cudaEventRecord(bMinusComplete, bMinus);
        cudaStreamWaitEvent(bPlus, bMinusComplete);

        // Start graph activities
        elementwiseProduct<<<gridSize, BLOCK_SIZE, 0, bMinus>>>(b, b, sol1, NUM_ELEMENTS);

        // Continue recording kernels...

        // Join the bPlus stream back into bMinus
        cudaEventRecord(bPlusComplete, bPlus);
        cudaStreamWaitEvent(bMinus, bPlusComplete);

    cudaStreamEndCapture(bMinus, &quadraticGraph);

    cudaEventDestroy(bPlusComplete);
    cudaEventDestroy(bMinusComplete);

    cudaStreamDestroy(bMinus);
    cudaStreamDestroy(bPlus);

    return quadraticGraph;
```
Next, let's build a simple function to time our graphs which will accept the number of times we want to launch the graph each time we record a new time, as well as the graph executable that should be launched.
```cuda
float timeGraph(cudaGraphExec_t graph, int iterations) {
    cudaEvent_t clockStart, clockStop;
    cudaEventCreate(&clockStart);
    cudaEventCreate(&clockStop);

    cudaEventRecord(clockStart);
        for(int i=0; i<iterations; i++)
        cudaGraphLaunch(graph, 0);
    cudaEventRecord(clockStop);
    cudaEventSynchronize(clockStop);

    float timeElapsed;
    cudaEventTimeElapsed(&timeElapsed, clockStart, clockStop);

    return timeElapsed;
}
```